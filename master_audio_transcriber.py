import logging
import os
import queue
import signal
import threading
import time
import uuid
import wave
from dataclasses import dataclass
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Dict, Optional

from flask import Flask, jsonify, render_template, request
import numpy as np
import sounddevice as sd
import whisper


SAMPLE_RATE = 16000
CHUNK_DURATION = 300
AUDIO_DIR = "./audios"
PROCESSED_DIR = "./processed"
LOG_FILE = "./logs/app.log"
MODEL_SIZE = "base"

CHANNELS = 1
SAMPLE_WIDTH_BYTES = 2
RECORDER_RETRY_DELAY = 5.0
MAX_LOG_BYTES = 5 * 1024 * 1024
LOG_BACKUP_COUNT = 3
TEMP_EXTENSION = ".tmp"
TRANSCRIPTIONS_DIR = "./transcripciones"
AVAILABLE_MODELS = ("tiny", "base", "small", "medium")
JOB_QUEUE_TIMEOUT = 1.0
MAX_RESULT_PREVIEW = 50000
STATUS_POLL_INTERVAL = 1.5


@dataclass(frozen=True)
class AppPaths:
    audio_dir: Path
    processed_dir: Path
    log_file: Path
    transcriptions_dir: Path


@dataclass
class TranscriptionJob:
    job_id: str
    filename: str
    model_name: str
    overwrite: bool = False
    estado: str = "pendiente"
    mensaje: str = ""
    resultado: str = ""
    warning: str = ""
    salida: str = ""
    creado_en: str = ""
    actualizado_en: str = ""

    def to_dict(self) -> Dict[str, str]:
        return {
            "job_id": self.job_id,
            "filename": self.filename,
            "model_name": self.model_name,
            "overwrite": self.overwrite,
            "estado": self.estado,
            "mensaje": self.mensaje,
            "resultado": self.resultado[-MAX_RESULT_PREVIEW:],
            "warning": self.warning,
            "salida": self.salida,
            "creado_en": self.creado_en,
            "actualizado_en": self.actualizado_en,
        }


class ModelCache:
    """Mantiene modelos Whisper en memoria para reutilizarlos entre solicitudes."""

    def __init__(self, logger: logging.Logger) -> None:
        self.logger = logger
        self._models: Dict[str, object] = {}
        self._lock = threading.Lock()

    def get_model(self, model_name: str):
        if model_name not in AVAILABLE_MODELS:
            raise ValueError(f"Modelo no permitido: {model_name}")

        with self._lock:
            model = self._models.get(model_name)
            if model is not None:
                self.logger.info("Reutilizando modelo Whisper '%s' desde cache.", model_name)
                return model

            self.logger.info("Cargando modelo Whisper '%s'.", model_name)
            model = whisper.load_model(model_name)
            self._models[model_name] = model
            self.logger.info("Modelo Whisper '%s' cargado correctamente.", model_name)
            return model


class AudioRecorder(threading.Thread):
    """Graba audio continuo en fragmentos WAV y deja los archivos en ./audios."""

    def __init__(
        self,
        logger: logging.Logger,
        paths: AppPaths,
        shutdown_event: threading.Event,
        stop_recording_event: threading.Event,
        status_callback,
    ) -> None:
        super().__init__(name="AudioRecorder", daemon=True)
        self.logger = logger
        self.paths = paths
        self.shutdown_event = shutdown_event
        self.stop_recording_event = stop_recording_event
        self.status_callback = status_callback

    def run(self) -> None:
        self.logger.info("Hilo de grabacion iniciado.")
        try:
            while not self.shutdown_event.is_set() and not self.stop_recording_event.is_set():
                try:
                    device_config = self._select_input_device()
                    self._record_chunk(device_config)
                except Exception as exc:
                    self.logger.error(
                        "Fallo en la grabacion de audio: %s. Reintentando en %.1f segundos.",
                        exc,
                        RECORDER_RETRY_DELAY,
                    )
                    if self._wait_with_interrupt(RECORDER_RETRY_DELAY):
                        break
        finally:
            self.status_callback(recording=False, current_file="")
            self.logger.info("Hilo de grabacion detenido.")

    def _select_input_device(self) -> dict:
        try:
            devices = sd.query_devices()
            hostapis = sd.query_hostapis()
        except Exception as exc:
            raise RuntimeError(f"No se pudieron consultar los dispositivos de audio: {exc}") from exc

        for index, device in enumerate(devices):
            hostapi_name = hostapis[device["hostapi"]]["name"].lower()
            if "wasapi" in hostapi_name and device["max_output_channels"] >= 1:
                self.logger.info(
                    "Usando captura de audio del sistema con WASAPI loopback en '%s'.",
                    device["name"],
                )
                return {
                    "device": index,
                    "channels": CHANNELS,
                    "dtype": "int16",
                    "samplerate": SAMPLE_RATE,
                    "extra_settings": sd.WasapiSettings(loopback=True),
                }

        try:
            default_input, _ = sd.default.device
            if default_input is not None and default_input >= 0:
                device = devices[default_input]
                if device["max_input_channels"] >= 1:
                    self.logger.warning(
                        "No se encontro loopback del sistema. Se usara el microfono predeterminado '%s'.",
                        device["name"],
                    )
                    return {
                        "device": default_input,
                        "channels": CHANNELS,
                        "dtype": "int16",
                        "samplerate": SAMPLE_RATE,
                    }
        except Exception:
            pass

        for index, device in enumerate(devices):
            if device["max_input_channels"] >= 1:
                self.logger.warning(
                    "No se encontro dispositivo predeterminado valido. Se usara '%s'.",
                    device["name"],
                )
                return {
                    "device": index,
                    "channels": CHANNELS,
                    "dtype": "int16",
                    "samplerate": SAMPLE_RATE,
                }

        raise RuntimeError("No hay dispositivos de entrada o loopback disponibles.")

    def _record_chunk(self, device_config: dict) -> None:
        frames_needed = int(SAMPLE_RATE * CHUNK_DURATION)
        start_time = datetime.now()
        final_name = f"{start_time.strftime('%Y%m%d_%H%M%S')}.wav"
        temp_path = self.paths.audio_dir / f"{final_name}{TEMP_EXTENSION}"
        final_path = self.paths.audio_dir / final_name

        self.status_callback(recording=True, current_file=final_name)
        self.logger.info("Iniciando nueva grabacion: %s", final_name)

        recorded_frames = []
        lock = threading.Lock()

        def callback(indata, frames, callback_time, status) -> None:
            if status:
                self.logger.warning("Aviso del dispositivo de audio: %s", status)
            with lock:
                recorded_frames.append(indata.copy())

        stream = None
        try:
            stream = sd.InputStream(callback=callback, blocksize=0, **device_config)
            with stream:
                end_time = time.time() + CHUNK_DURATION
                while time.time() < end_time and not self.shutdown_event.is_set():
                    time.sleep(0.2)

            with lock:
                if recorded_frames:
                    audio = np.concatenate(recorded_frames, axis=0)
                else:
                    audio = np.empty((0, CHANNELS), dtype=np.int16)

            if audio.size == 0:
                self.logger.warning("El fragmento %s no contiene audio util. Se descarta.", final_name)
                return

            audio = audio[:frames_needed]
            mono_audio = audio.reshape(-1).astype(np.int16, copy=False)
            self._write_wav(temp_path, mono_audio)
            temp_path.replace(final_path)
            self.logger.info("Archivo de audio guardado correctamente: %s", final_path)
        except Exception as exc:
            self._safe_remove(temp_path)
            raise RuntimeError(f"No se pudo completar la grabacion del fragmento {final_name}: {exc}") from exc
        finally:
            self.status_callback(recording=True, current_file="")
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass

    def _write_wav(self, path: Path, audio: np.ndarray) -> None:
        try:
            with wave.open(str(path), "wb") as wav_file:
                wav_file.setnchannels(CHANNELS)
                wav_file.setsampwidth(SAMPLE_WIDTH_BYTES)
                wav_file.setframerate(SAMPLE_RATE)
                wav_file.writeframes(audio.tobytes())
        except Exception as exc:
            raise RuntimeError(f"No se pudo escribir el WAV temporal '{path.name}': {exc}") from exc

    def _wait_with_interrupt(self, seconds: float) -> bool:
        end_time = time.time() + seconds
        while time.time() < end_time:
            if self.shutdown_event.is_set() or self.stop_recording_event.is_set():
                return True
            time.sleep(0.2)
        return False

    @staticmethod
    def _safe_remove(path: Path) -> None:
        try:
            if path.exists():
                path.unlink()
        except Exception:
            pass


class RecordingController:
    """Controla el ciclo de vida del grabador de forma segura para varios hilos."""

    def __init__(self, logger: logging.Logger, paths: AppPaths, shutdown_event: threading.Event) -> None:
        self.logger = logger
        self.paths = paths
        self.shutdown_event = shutdown_event
        self._lock = threading.Lock()
        self._stop_recording_event = threading.Event()
        self._recorder: Optional[AudioRecorder] = None
        self._recording = False
        self._current_file = ""

    def start_recording(self) -> Dict[str, str]:
        with self._lock:
            self._cleanup_finished_thread_locked()
            if self._recording:
                return {
                    "ok": True,
                    "mensaje": "La grabacion ya estaba activa.",
                    "recording": True,
                    "current_file": self._current_file,
                }

            self._stop_recording_event = threading.Event()
            recorder = AudioRecorder(
                self.logger,
                self.paths,
                self.shutdown_event,
                self._stop_recording_event,
                self._update_status,
            )
            self._recorder = recorder
            self._recording = True
            self._current_file = ""
            try:
                recorder.start()
                self.logger.info("Solicitud de inicio de grabacion aceptada.")
                return {
                    "ok": True,
                    "mensaje": "Grabacion iniciada.",
                    "recording": True,
                    "current_file": self._current_file,
                }
            except Exception as exc:
                self._recording = False
                self._recorder = None
                self.logger.error("No se pudo iniciar la grabacion: %s", exc)
                raise RuntimeError(f"No se pudo iniciar la grabacion: {exc}") from exc

    def stop_recording(self) -> Dict[str, str]:
        with self._lock:
            self._cleanup_finished_thread_locked()
            if not self._recording:
                return {
                    "ok": True,
                    "mensaje": "La grabacion ya estaba detenida.",
                    "recording": False,
                    "current_file": self._current_file,
                }

            self._stop_recording_event.set()
            current_file = self._current_file
            self.logger.info("Solicitud de detencion de grabacion recibida.")
            return {
                "ok": True,
                "mensaje": "La grabacion se detendra al cerrar el fragmento actual.",
                "recording": True,
                "current_file": current_file,
            }

    def shutdown(self) -> None:
        with self._lock:
            self._stop_recording_event.set()
            recorder = self._recorder
        if recorder is not None and recorder.is_alive():
            recorder.join(timeout=CHUNK_DURATION + 10)

    def get_status(self) -> Dict[str, str]:
        with self._lock:
            self._cleanup_finished_thread_locked()
            return {
                "recording": self._recording,
                "current_file": self._current_file,
                "estado": "grabando" if self._recording else "detenido",
            }

    def _update_status(self, recording: bool, current_file: str) -> None:
        with self._lock:
            self._recording = recording
            self._current_file = current_file
            if not recording:
                self._recorder = None

    def _cleanup_finished_thread_locked(self) -> None:
        if self._recorder is not None and not self._recorder.is_alive():
            self._recorder = None
            self._recording = False
            self._current_file = ""


class ManualTranscriptionService:
    """Gestiona trabajos manuales de transcripcion sin bloquear el servidor web."""

    def __init__(self, logger: logging.Logger, paths: AppPaths, shutdown_event: threading.Event) -> None:
        self.logger = logger
        self.paths = paths
        self.shutdown_event = shutdown_event
        self.model_cache = ModelCache(logger)
        self.jobs: Dict[str, TranscriptionJob] = {}
        self.jobs_lock = threading.Lock()
        self.queue: "queue.Queue[str]" = queue.Queue()
        self.worker = threading.Thread(target=self._worker_loop, name="WhisperWorker", daemon=True)
        self.worker.start()

    def create_job(self, filename: str, model_name: str, overwrite: bool = False) -> TranscriptionJob:
        audio_path = self.paths.audio_dir / filename
        transcription_path = self._build_transcription_path(filename)

        if not audio_path.exists() or not audio_path.is_file():
            raise FileNotFoundError("El archivo seleccionado no existe o ya no esta disponible.")

        if model_name not in AVAILABLE_MODELS:
            raise ValueError("Modelo no valido.")

        if transcription_path.exists() and not overwrite:
            raise FileExistsError("Ya transcrito")

        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        job = TranscriptionJob(
            job_id=uuid.uuid4().hex,
            filename=filename,
            model_name=model_name,
            overwrite=overwrite,
            estado="pendiente",
            mensaje="Trabajo en cola.",
            creado_en=now,
            actualizado_en=now,
        )

        with self.jobs_lock:
            self.jobs[job.job_id] = job

        self.queue.put(job.job_id)
        self.logger.info(
            "Trabajo de transcripcion encolado. Archivo: %s, modelo: %s, sobrescribir: %s",
            filename,
            model_name,
            overwrite,
        )
        return job

    def get_job(self, job_id: str) -> Optional[TranscriptionJob]:
        with self.jobs_lock:
            return self.jobs.get(job_id)

    def shutdown(self) -> None:
        if self.worker.is_alive():
            self.worker.join(timeout=5)

    def _worker_loop(self) -> None:
        self.logger.info("Hilo de transcripcion manual iniciado.")
        while not self.shutdown_event.is_set():
            try:
                job_id = self.queue.get(timeout=JOB_QUEUE_TIMEOUT)
            except queue.Empty:
                continue

            try:
                self._process_job(job_id)
            except Exception as exc:
                self.logger.error("Error no controlado en el trabajador de Whisper: %s", exc)
            finally:
                self.queue.task_done()

        self.logger.info("Hilo de transcripcion manual detenido.")

    def _process_job(self, job_id: str) -> None:
        job = self.get_job(job_id)
        if job is None:
            return

        audio_path = self.paths.audio_dir / job.filename
        output_path = self._build_transcription_path(job.filename)

        self._update_job(job, estado="procesando", mensaje="Procesando...")
        self.logger.info("Iniciando transcripcion manual de '%s' con modelo '%s'.", job.filename, job.model_name)

        if not audio_path.exists():
            self._update_job(job, estado="error", mensaje="El archivo ya no existe.")
            self.logger.error("No se pudo transcribir '%s' porque el archivo no existe.", job.filename)
            return

        try:
            model = self.model_cache.get_model(job.model_name)
            result = model.transcribe(
                str(audio_path),
                language="es",
                fp16=False,
                condition_on_previous_text=False,
            )
            text = (result.get("text") or "").strip()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(text, encoding="utf-8")
            self._update_job(
                job,
                estado="completado",
                mensaje="Transcripcion completada.",
                resultado=text,
                salida=str(output_path),
            )
            self.logger.info("Transcripcion completada. Archivo guardado en: %s", output_path)
        except Exception as exc:
            self._update_job(job, estado="error", mensaje=f"Error de transcripcion: {exc}")
            self.logger.error("Fallo transcribiendo '%s': %s", job.filename, exc)

    def _update_job(self, job: TranscriptionJob, **changes) -> None:
        with self.jobs_lock:
            for key, value in changes.items():
                setattr(job, key, value)
            job.actualizado_en = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    @staticmethod
    def _build_transcription_path(filename: str) -> Path:
        return (Path.cwd() / TRANSCRIPTIONS_DIR / f"{Path(filename).stem}.txt").resolve()


class Application:
    """Coordina servidor web, control manual de grabacion y transcripcion."""

    def __init__(self) -> None:
        base_dir = Path.cwd()
        self.paths = AppPaths(
            audio_dir=(base_dir / AUDIO_DIR).resolve(),
            processed_dir=(base_dir / PROCESSED_DIR).resolve(),
            log_file=(base_dir / LOG_FILE).resolve(),
            transcriptions_dir=(base_dir / TRANSCRIPTIONS_DIR).resolve(),
        )
        self._ensure_directories()
        self.logger = self._setup_logging(self.paths.log_file)
        self.shutdown_event = threading.Event()
        self.recording_controller = RecordingController(self.logger, self.paths, self.shutdown_event)
        self.transcriptions = ManualTranscriptionService(self.logger, self.paths, self.shutdown_event)
        self.flask_app = self._create_flask_app()

    def _ensure_directories(self) -> None:
        self.paths.audio_dir.mkdir(parents=True, exist_ok=True)
        self.paths.processed_dir.mkdir(parents=True, exist_ok=True)
        self.paths.transcriptions_dir.mkdir(parents=True, exist_ok=True)
        self.paths.log_file.parent.mkdir(parents=True, exist_ok=True)

    def _setup_logging(self, log_file: Path) -> logging.Logger:
        logger = logging.getLogger("audio_master")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        logger.propagate = False

        formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(threadName)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=MAX_LOG_BYTES,
            backupCount=LOG_BACKUP_COUNT,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        return logger

    def _create_flask_app(self) -> Flask:
        app = Flask(__name__)
        app.config["JSON_AS_ASCII"] = False
        app.config["TEMPLATES_AUTO_RELOAD"] = True

        @app.get("/")
        def index():
            return render_template(
                "index.html",
                audios=self._list_audio_files(),
                modelos=AVAILABLE_MODELS,
                modelo_default=MODEL_SIZE,
                estado_grabacion=self.recording_controller.get_status(),
                intervalo_estado=STATUS_POLL_INTERVAL,
            )

        @app.post("/start-recording")
        def start_recording():
            try:
                result = self.recording_controller.start_recording()
                return jsonify({"ok": True, **result})
            except Exception as exc:
                self.logger.error("Error iniciando la grabacion desde la web: %s", exc)
                return jsonify({"ok": False, "mensaje": str(exc)}), 500

        @app.post("/stop-recording")
        def stop_recording():
            try:
                result = self.recording_controller.stop_recording()
                return jsonify({"ok": True, **result})
            except Exception as exc:
                self.logger.error("Error deteniendo la grabacion desde la web: %s", exc)
                return jsonify({"ok": False, "mensaje": str(exc)}), 500

        @app.get("/status")
        def status():
            try:
                return jsonify({"ok": True, **self.recording_controller.get_status()})
            except Exception as exc:
                self.logger.error("Error consultando el estado de grabacion: %s", exc)
                return jsonify({"ok": False, "mensaje": str(exc)}), 500

        @app.post("/transcribir")
        def transcribir():
            payload = request.get_json(silent=True) or request.form
            filename = str(payload.get("filename", "")).strip()
            model_name = str(payload.get("model_name", MODEL_SIZE)).strip().lower()
            overwrite = str(payload.get("overwrite", "false")).lower() in {"1", "true", "si", "on"}

            if not filename:
                return jsonify({"ok": False, "mensaje": "Debes seleccionar un archivo."}), 400

            try:
                job = self.transcriptions.create_job(filename, model_name, overwrite=overwrite)
                return jsonify({"ok": True, "job_id": job.job_id, "mensaje": "Trabajo encolado."})
            except FileExistsError:
                return jsonify({"ok": False, "mensaje": "Ya transcrito", "ya_transcrito": True}), 409
            except FileNotFoundError as exc:
                return jsonify({"ok": False, "mensaje": str(exc)}), 404
            except ValueError as exc:
                return jsonify({"ok": False, "mensaje": str(exc)}), 400
            except Exception as exc:
                self.logger.error("Error creando trabajo manual: %s", exc)
                return jsonify({"ok": False, "mensaje": f"No se pudo encolar la transcripcion: {exc}"}), 500

        @app.get("/estado/<job_id>")
        def estado(job_id: str):
            job = self.transcriptions.get_job(job_id)
            if job is None:
                return jsonify({"ok": False, "mensaje": "Trabajo no encontrado."}), 404
            return jsonify({"ok": True, "job": job.to_dict()})

        return app

    def _list_audio_files(self):
        files = []
        for path in self.paths.audio_dir.glob("*.wav"):
            try:
                stat = path.stat()
                files.append(
                    {
                        "filename": path.name,
                        "size": self._format_size(stat.st_size),
                        "size_bytes": stat.st_size,
                        "date": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                        "timestamp": stat.st_mtime,
                        "transcribed": self.transcriptions._build_transcription_path(path.name).exists(),
                    }
                )
            except OSError as exc:
                self.logger.warning("No se pudo leer metadatos de '%s': %s", path, exc)
        files.sort(key=lambda item: item["timestamp"], reverse=True)
        return files

    @staticmethod
    def _format_size(size_bytes: int) -> str:
        if size_bytes < 1024:
            return f"{size_bytes} B"
        if size_bytes < 1024 * 1024:
            return f"{size_bytes / 1024:.1f} KB"
        return f"{size_bytes / (1024 * 1024):.2f} MB"

    def start(self) -> None:
        self._register_signals()
        self.logger.info("Aplicacion iniciada.")
        self.logger.info("Directorio de audios: %s", self.paths.audio_dir)
        self.logger.info("Directorio de transcripciones: %s", self.paths.transcriptions_dir)
        self._run_server()

    def _run_server(self) -> None:
        try:
            self.flask_app.run(host="0.0.0.0", port=5000, debug=False, threaded=True, use_reloader=False)
        finally:
            self.shutdown()
            self._wait_for_shutdown()

    def shutdown(self) -> None:
        if self.shutdown_event.is_set():
            return
        self.logger.info("Solicitando detencion de los componentes.")
        self.shutdown_event.set()

    def _wait_for_shutdown(self) -> None:
        self.recording_controller.shutdown()
        self.transcriptions.shutdown()
        self.logger.info("Aplicacion detenida.")

    def _register_signals(self) -> None:
        def handler(signum, frame) -> None:
            self.logger.info("Senal %s recibida. Iniciando cierre ordenado.", signum)
            self.shutdown()

        for signame in ("SIGINT", "SIGTERM"):
            if hasattr(signal, signame):
                signal.signal(getattr(signal, signame), handler)


def main() -> None:
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    app = Application()
    app.start()


if __name__ == "__main__":
    main()
