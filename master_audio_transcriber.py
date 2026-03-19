
import gc
import logging
import os
import queue
import signal
import threading
import time
import uuid
import wave
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Dict, List, Optional

from flask import Flask, jsonify, render_template, request, send_file
import numpy as np
import sounddevice as sd
import whisper
from werkzeug.utils import secure_filename


SAMPLE_RATE = 16000
CHUNK_DURATION = 300
AUDIO_DIR = "./audios"
PROCESSED_DIR = "./processed"
LOG_FILE = "./logs/app.log"
MODEL_SIZE = "base"
AUTO_TRANSCRIBE_ON_STOP = True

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
MAX_MODELS = 2
MAX_JOBS = 100


@dataclass(frozen=True)
class AppPaths:
    audio_dir: Path
    processed_dir: Path
    log_file: Path
    transcriptions_dir: Path


@dataclass
class TranscriptionJob:
    job_id: str
    job_type: str
    target: str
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
            "job_type": self.job_type,
            "target": self.target,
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
    """Mantiene un cache acotado de modelos Whisper en memoria."""

    def __init__(self, logger: logging.Logger) -> None:
        self.logger = logger
        self._models: "OrderedDict[str, object]" = OrderedDict()
        self._lock = threading.Lock()

    def get_model(self, model_name: str):
        if model_name not in AVAILABLE_MODELS:
            raise ValueError(f"Modelo no permitido: {model_name}")

        with self._lock:
            model = self._models.get(model_name)
            if model is not None:
                self.logger.info("Reutilizando modelo Whisper '%s' desde cache.", model_name)
                return model

            if len(self._models) >= MAX_MODELS:
                old_name, old_model = self._models.popitem(last=False)
                self.logger.info("Liberando modelo Whisper '%s' para respetar el limite de cache.", old_name)
                del old_model
                gc.collect()

            self.logger.info("Cargando modelo Whisper '%s'.", model_name)
            model = whisper.load_model(model_name)
            self._models[model_name] = model
            self.logger.info("Modelo Whisper '%s' cargado correctamente.", model_name)
            return model


class AudioRecorder(threading.Thread):
    """Graba audio continuo en fragmentos WAV dentro de una carpeta de sesion."""

    def __init__(
        self,
        logger: logging.Logger,
        shutdown_event: threading.Event,
        stop_recording_event: threading.Event,
        session_name: str,
        session_dir: Path,
        status_callback,
    ) -> None:
        super().__init__(name="AudioRecorder", daemon=True)
        self.logger = logger
        self.shutdown_event = shutdown_event
        self.stop_recording_event = stop_recording_event
        self.session_name = session_name
        self.session_dir = session_dir
        self.status_callback = status_callback

    def run(self) -> None:
        self.logger.info("Hilo de grabacion iniciado para la sesion '%s'.", self.session_name)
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
            self.status_callback(recording=False, current_file="", current_session="")
            self.logger.info("Hilo de grabacion detenido para la sesion '%s'.", self.session_name)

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
        temp_path = self.session_dir / f"{final_name}{TEMP_EXTENSION}"
        final_path = self.session_dir / final_name
        relative_path = Path(self.session_name) / final_name

        self.status_callback(
            recording=True,
            current_file=str(relative_path).replace("\\", "/"),
            current_session=self.session_name,
        )
        self.logger.info("Iniciando nueva grabacion: %s", relative_path)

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
                self.logger.warning("El fragmento %s no contiene audio util. Se descarta.", relative_path)
                return

            audio = audio[:frames_needed]
            mono_audio = audio.reshape(-1).astype(np.int16, copy=False)
            self._write_wav(temp_path, mono_audio)
            temp_path.replace(final_path)
            self.logger.info("Archivo de audio guardado correctamente: %s", final_path)
        except Exception as exc:
            self._safe_remove(temp_path)
            raise RuntimeError(f"No se pudo completar la grabacion del fragmento {relative_path}: {exc}") from exc
        finally:
            self.status_callback(recording=True, current_file="", current_session=self.session_name)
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

    def __init__(self, logger: logging.Logger, paths: AppPaths, shutdown_event: threading.Event, on_session_stopped=None) -> None:
        self.logger = logger
        self.paths = paths
        self.shutdown_event = shutdown_event
        self.on_session_stopped = on_session_stopped
        self._lock = threading.Lock()
        self._stop_recording_event = threading.Event()
        self._recorder: Optional[AudioRecorder] = None
        self._recording = False
        self._current_file = ""
        self._current_session = ""

    def start_recording(self) -> Dict[str, str]:
        with self._lock:
            self._cleanup_finished_thread_locked()
            if self._recording:
                return {
                    "ok": True,
                    "mensaje": "La grabacion ya estaba activa.",
                    "recording": True,
                    "current_file": self._current_file,
                    "current_session": self._current_session,
                }

            session_name = datetime.now().strftime("session_%Y_%m_%d_%H_%M_%S")
            session_dir = self.paths.audio_dir / session_name
            session_dir.mkdir(parents=True, exist_ok=True)

            self._stop_recording_event = threading.Event()
            recorder = AudioRecorder(
                self.logger,
                self.shutdown_event,
                self._stop_recording_event,
                session_name,
                session_dir,
                self._update_status,
            )
            self._recorder = recorder
            self._recording = True
            self._current_file = ""
            self._current_session = session_name
            try:
                recorder.start()
                self.logger.info("Solicitud de inicio de grabacion aceptada para la sesion '%s'.", session_name)
                return {
                    "ok": True,
                    "mensaje": f"Grabacion iniciada en la sesion '{session_name}'.",
                    "recording": True,
                    "current_file": self._current_file,
                    "current_session": self._current_session,
                }
            except Exception as exc:
                self._recording = False
                self._recorder = None
                self._current_session = ""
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
                    "current_session": self._current_session,
                }

            self._stop_recording_event.set()
            self.logger.info("Solicitud de detencion de grabacion recibida para la sesion '%s'.", self._current_session)
            return {
                "ok": True,
                "mensaje": "La grabacion se detendra al cerrar el fragmento actual.",
                "recording": True,
                "current_file": self._current_file,
                "current_session": self._current_session,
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
                "current_session": self._current_session,
                "estado": "grabando" if self._recording else "detenido",
            }

    def _update_status(self, recording: bool, current_file: str, current_session: str) -> None:
        session_to_finalize = None
        with self._lock:
            previous_session = self._current_session
            self._recording = recording
            self._current_file = current_file
            self._current_session = current_session
            if not recording:
                self._recorder = None
                session_to_finalize = previous_session

        if not recording and session_to_finalize and self.on_session_stopped is not None:
            try:
                self.on_session_stopped(session_to_finalize)
            except Exception as exc:
                self.logger.error("No se pudo ejecutar la accion post-grabacion para '%s': %s", session_to_finalize, exc)

    def _cleanup_finished_thread_locked(self) -> None:
        if self._recorder is not None and not self._recorder.is_alive():
            self._recorder = None
            self._recording = False
            self._current_file = ""
            self._current_session = ""


class ManualTranscriptionService:
    """Gestiona trabajos de transcripcion y fusion sin bloquear el servidor web."""

    def __init__(self, logger: logging.Logger, paths: AppPaths, shutdown_event: threading.Event) -> None:
        self.logger = logger
        self.paths = paths
        self.shutdown_event = shutdown_event
        self.model_cache = ModelCache(logger)
        self.jobs: "OrderedDict[str, TranscriptionJob]" = OrderedDict()
        self.jobs_lock = threading.Lock()
        self.queue: "queue.Queue[str]" = queue.Queue()
        self.worker = threading.Thread(target=self._worker_loop, name="WhisperWorker", daemon=True)
        self.worker.start()

    def create_job(self, filename: str, model_name: str, overwrite: bool = False) -> TranscriptionJob:
        relative_path = self._normalize_audio_relative_path(filename)
        audio_path = self._audio_abspath(relative_path)
        transcription_path = self._build_transcription_path(relative_path)

        if not audio_path.exists() or not audio_path.is_file():
            raise FileNotFoundError("El archivo seleccionado no existe o ya no esta disponible.")

        if model_name not in AVAILABLE_MODELS:
            raise ValueError("Modelo no valido.")

        with self.jobs_lock:
            if self._has_active_duplicate_locked("archivo", relative_path):
                raise RuntimeError("Ya hay una transcripcion en curso para este archivo")

        if transcription_path.exists() and not overwrite:
            raise FileExistsError("Ya transcrito")

        job = self._create_job_locked("archivo", relative_path, model_name, overwrite, "Trabajo en cola.")
        self.queue.put(job.job_id)
        self.logger.info("[JOB %s] ENCOLADO - %s - modelo: %s", job.job_id, relative_path, model_name)
        return job

    def create_session_job(self, session_name: str, model_name: str, overwrite: bool = False) -> TranscriptionJob:
        session_name = self._normalize_session_name(session_name)
        session_dir = self._session_abspath(session_name)
        if not session_dir.exists() or not session_dir.is_dir():
            raise FileNotFoundError("La sesion seleccionada no existe.")

        wav_files = self._list_session_audio_files(session_name)
        if not wav_files:
            raise FileNotFoundError("La sesion no contiene archivos WAV.")

        with self.jobs_lock:
            if self._has_active_duplicate_locked("sesion", session_name):
                raise RuntimeError("Ya hay una transcripcion en curso para esta sesion")

        job = self._create_job_locked("sesion", session_name, model_name, overwrite, "Trabajo de sesion en cola.")
        self.queue.put(job.job_id)
        self.logger.info("[JOB %s] ENCOLADO - sesion:%s - modelo: %s", job.job_id, session_name, model_name)
        return job

    def create_jobs_for_all(self, model_name: str, overwrite: bool = False) -> Dict[str, int]:
        if model_name not in AVAILABLE_MODELS:
            raise ValueError("Modelo no valido.")

        total_archivos = 0
        ya_transcritos = 0
        nuevos_encolados = 0

        for path in sorted(self.paths.audio_dir.rglob("*.wav")):
            total_archivos += 1
            relative_path = path.relative_to(self.paths.audio_dir).as_posix()
            transcription_path = self._build_transcription_path(relative_path)
            with self.jobs_lock:
                if self._has_active_duplicate_locked("archivo", relative_path):
                    continue
            if transcription_path.exists() and not overwrite:
                ya_transcritos += 1
                continue
            self.create_job(relative_path, model_name, overwrite=overwrite)
            nuevos_encolados += 1

        return {
            "total_archivos": total_archivos,
            "ya_transcritos": ya_transcritos,
            "nuevos_encolados": nuevos_encolados,
        }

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

        if job.job_type == "archivo":
            self._process_single_file_job(job)
        elif job.job_type == "sesion":
            self._process_session_job(job)
        else:
            self._update_job(job, estado="error", mensaje="Tipo de trabajo no soportado.")

    def _process_single_file_job(self, job: TranscriptionJob) -> None:
        audio_path = self._audio_abspath(job.target)
        output_path = self._build_transcription_path(job.target)
        self._update_job(job, estado="procesando", mensaje="Procesando...")
        self.logger.info("[JOB %s] INICIO - %s - modelo: %s", job.job_id, job.target, job.model_name)

        if not audio_path.exists():
            self._update_job(job, estado="error", mensaje="El archivo ya no existe.")
            self.logger.error("[JOB %s] ERROR: el archivo no existe - %s - modelo: %s", job.job_id, job.target, job.model_name)
            return

        try:
            text = self._transcribe_file(audio_path, job.model_name)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(text, encoding="utf-8")
            self._update_job(
                job,
                estado="completado",
                mensaje="Transcripcion completada.",
                resultado=text,
                salida=output_path.relative_to(self.paths.transcriptions_dir).as_posix(),
            )
            self.logger.info("[JOB %s] FIN OK - %s - modelo: %s", job.job_id, job.target, job.model_name)
        except Exception as exc:
            self._update_job(job, estado="error", mensaje=f"Error de transcripcion: {exc}")
            self.logger.error("[JOB %s] ERROR: %s - %s - modelo: %s", job.job_id, exc, job.target, job.model_name)

    def _process_session_job(self, job: TranscriptionJob) -> None:
        session_name = self._normalize_session_name(job.target)
        wav_files = self._list_session_audio_files(session_name)
        if not wav_files:
            self._update_job(job, estado="error", mensaje="La sesion no contiene archivos WAV.")
            self.logger.error("[JOB %s] ERROR: sesion vacia - %s - modelo: %s", job.job_id, session_name, job.model_name)
            return

        self._update_job(job, estado="procesando", mensaje="Procesando sesion completa...")
        self.logger.info("[JOB %s] INICIO - sesion:%s - modelo: %s", job.job_id, session_name, job.model_name)
        merged_texts: List[str] = []
        processed_count = 0

        try:
            for relative_audio in wav_files:
                audio_path = self._audio_abspath(relative_audio)
                single_txt_path = self._build_transcription_path(relative_audio)
                if single_txt_path.exists() and not job.overwrite:
                    text = single_txt_path.read_text(encoding="utf-8")
                else:
                    text = self._transcribe_file(audio_path, job.model_name)
                    single_txt_path.parent.mkdir(parents=True, exist_ok=True)
                    single_txt_path.write_text(text, encoding="utf-8")
                timestamp = datetime.fromtimestamp(audio_path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                merged_texts.append(f"[{timestamp}]\n{text.strip()}\n")
                processed_count += 1

            session_output = self._build_session_transcription_path(session_name)
            session_output.write_text("\n".join(merged_texts).strip() + "\n", encoding="utf-8")
            merged_preview = "\n".join(merged_texts).strip()
            self._update_job(
                job,
                estado="completado",
                mensaje=f"Sesion transcrita correctamente. Fragmentos procesados: {processed_count}.",
                resultado=merged_preview,
                salida=session_output.relative_to(self.paths.transcriptions_dir).as_posix(),
            )
            self.logger.info("[JOB %s] FIN OK - sesion:%s - modelo: %s", job.job_id, session_name, job.model_name)
        except Exception as exc:
            self._update_job(job, estado="error", mensaje=f"Error de transcripcion de sesion: {exc}")
            self.logger.error("[JOB %s] ERROR: %s - sesion:%s - modelo: %s", job.job_id, exc, session_name, job.model_name)

    def _transcribe_file(self, audio_path: Path, model_name: str) -> str:
        model = self.model_cache.get_model(model_name)
        result = model.transcribe(
            str(audio_path),
            language="es",
            fp16=False,
            condition_on_previous_text=False,
        )
        return (result.get("text") or "").strip()

    def _create_job_locked(self, job_type: str, target: str, model_name: str, overwrite: bool, message: str) -> TranscriptionJob:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        job = TranscriptionJob(
            job_id=uuid.uuid4().hex,
            job_type=job_type,
            target=target,
            model_name=model_name,
            overwrite=overwrite,
            estado="pendiente",
            mensaje=message,
            creado_en=now,
            actualizado_en=now,
        )
        with self.jobs_lock:
            self.jobs[job.job_id] = job
            self._cleanup_jobs_locked()
        return job

    def _update_job(self, job: TranscriptionJob, **changes) -> None:
        with self.jobs_lock:
            for key, value in changes.items():
                setattr(job, key, value)
            job.actualizado_en = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self._cleanup_jobs_locked()

    def _cleanup_jobs_locked(self) -> None:
        while len(self.jobs) > MAX_JOBS:
            removable_id = None
            for job_id, job in self.jobs.items():
                if job.estado in {"completado", "error"}:
                    removable_id = job_id
                    break
            if removable_id is None:
                break
            removed = self.jobs.pop(removable_id)
            self.logger.info("Eliminando trabajo antiguo de memoria: %s (%s).", removed.job_id, removed.target)

    def _has_active_duplicate_locked(self, job_type: str, target: str) -> bool:
        for job in self.jobs.values():
            if job.job_type == job_type and job.target == target and job.estado in {"pendiente", "procesando"}:
                return True
        return False

    def _list_session_audio_files(self, session_name: str) -> List[str]:
        session_dir = self._session_abspath(session_name)
        files = [path for path in session_dir.glob("*.wav") if path.is_file()]
        files.sort(key=lambda item: item.stat().st_mtime)
        return [path.relative_to(self.paths.audio_dir).as_posix() for path in files]

    def _audio_abspath(self, relative_audio_path: str) -> Path:
        normalized = self._normalize_audio_relative_path(relative_audio_path)
        path = (self.paths.audio_dir / normalized).resolve()
        self._validate_inside_directory(path, self.paths.audio_dir, "Ruta de audio no valida.")
        return path

    def _session_abspath(self, session_name: str) -> Path:
        normalized = self._normalize_session_name(session_name)
        path = (self.paths.audio_dir / normalized).resolve()
        self._validate_inside_directory(path, self.paths.audio_dir, "Sesion no valida.")
        return path

    def _normalize_audio_relative_path(self, value: str) -> str:
        relative = Path(value.replace("\\", "/"))
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError("Ruta de audio no valida.")
        sanitized_parts = []
        for part in relative.parts:
            secure_part = secure_filename(part)
            if not secure_part or secure_part != part:
                raise ValueError("Ruta de audio no valida.")
            sanitized_parts.append(secure_part)
        return Path(*sanitized_parts).as_posix()

    def _normalize_session_name(self, value: str) -> str:
        session = Path(value.replace("\\", "/"))
        if session.is_absolute() or ".." in session.parts or len(session.parts) != 1:
            raise ValueError("Sesion no valida.")
        secure_part = secure_filename(session.name)
        if not secure_part or secure_part != session.name:
            raise ValueError("Sesion no valida.")
        return secure_part

    def _build_transcription_path(self, relative_audio_path: str) -> Path:
        normalized = self._normalize_audio_relative_path(relative_audio_path)
        path = (self.paths.transcriptions_dir / Path(normalized)).with_suffix(".txt").resolve()
        self._validate_inside_directory(path, self.paths.transcriptions_dir, "Ruta de transcripcion no valida.")
        return path

    def _build_session_transcription_path(self, session_name: str) -> Path:
        normalized = self._normalize_session_name(session_name)
        path = (self.paths.transcriptions_dir / f"{normalized}.txt").resolve()
        self._validate_inside_directory(path, self.paths.transcriptions_dir, "Ruta de transcripcion no valida.")
        return path

    @staticmethod
    def _validate_inside_directory(path: Path, base_dir: Path, error_message: str) -> None:
        if path != base_dir and base_dir not in path.parents:
            raise ValueError(error_message)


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
        self.transcriptions = ManualTranscriptionService(self.logger, self.paths, self.shutdown_event)
        self.recording_controller = RecordingController(
            self.logger,
            self.paths,
            self.shutdown_event,
            on_session_stopped=self._handle_session_stopped,
        )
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

    def _handle_session_stopped(self, session_name: str) -> None:
        if not AUTO_TRANSCRIBE_ON_STOP:
            return
        try:
            self.transcriptions.create_session_job(session_name, MODEL_SIZE, overwrite=False)
            self.logger.info("Auto-transcripcion encolada para la sesion '%s'.", session_name)
        except RuntimeError as exc:
            self.logger.warning("No se pudo auto-encolar la sesion '%s': %s", session_name, exc)
        except FileNotFoundError as exc:
            self.logger.warning("La sesion '%s' no pudo auto-transcribirse: %s", session_name, exc)
        except Exception as exc:
            self.logger.error("Fallo inesperado al auto-transcribir la sesion '%s': %s", session_name, exc)

    def _create_flask_app(self) -> Flask:
        app = Flask(__name__)
        app.config["JSON_AS_ASCII"] = False
        app.config["TEMPLATES_AUTO_RELOAD"] = True

        @app.get("/")
        def index():
            return render_template(
                "index.html",
                audios=self._list_audio_files(),
                sesiones=self._list_sessions(),
                modelos=AVAILABLE_MODELS,
                modelo_default=MODEL_SIZE,
                estado_grabacion=self.recording_controller.get_status(),
                intervalo_estado=STATUS_POLL_INTERVAL,
                auto_transcribe_on_stop=AUTO_TRANSCRIBE_ON_STOP,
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
            except RuntimeError as exc:
                return jsonify({"ok": False, "mensaje": str(exc)}), 409
            except (FileNotFoundError, ValueError) as exc:
                return jsonify({"ok": False, "mensaje": str(exc)}), 400
            except Exception as exc:
                self.logger.error("Error creando trabajo manual: %s", exc)
                return jsonify({"ok": False, "mensaje": f"No se pudo encolar la transcripcion: {exc}"}), 500

        @app.post("/transcribir-todos")
        def transcribir_todos():
            payload = request.get_json(silent=True) or request.form
            model_name = str(payload.get("model_name", MODEL_SIZE)).strip().lower()
            overwrite = str(payload.get("overwrite", "false")).lower() in {"1", "true", "si", "on"}
            try:
                summary = self.transcriptions.create_jobs_for_all(model_name, overwrite=overwrite)
                return jsonify({
                    "ok": True,
                    "mensaje": f"Trabajos creados: {summary['nuevos_encolados']}.",
                    **summary,
                })
            except Exception as exc:
                self.logger.error("Error en transcribir-todos: %s", exc)
                return jsonify({"ok": False, "mensaje": str(exc)}), 500

        @app.post("/transcribir-sesion")
        def transcribir_sesion():
            payload = request.get_json(silent=True) or request.form
            session_name = str(payload.get("session_name", "")).strip()
            model_name = str(payload.get("model_name", MODEL_SIZE)).strip().lower()
            overwrite = str(payload.get("overwrite", "false")).lower() in {"1", "true", "si", "on"}
            if not session_name:
                return jsonify({"ok": False, "mensaje": "Debes seleccionar una sesion."}), 400
            try:
                job = self.transcriptions.create_session_job(session_name, model_name, overwrite=overwrite)
                return jsonify({"ok": True, "job_id": job.job_id, "mensaje": "Trabajo de sesion encolado."})
            except RuntimeError as exc:
                return jsonify({"ok": False, "mensaje": str(exc)}), 409
            except (FileNotFoundError, ValueError) as exc:
                return jsonify({"ok": False, "mensaje": str(exc)}), 400
            except Exception as exc:
                self.logger.error("Error creando trabajo de sesion: %s", exc)
                return jsonify({"ok": False, "mensaje": str(exc)}), 500

        @app.get("/estado/<job_id>")
        def estado(job_id: str):
            job = self.transcriptions.get_job(job_id)
            if job is None:
                return jsonify({"ok": False, "mensaje": "Trabajo no encontrado."}), 404
            return jsonify({"ok": True, "job": job.to_dict()})

        @app.get("/descargar/<path:relative_path>")
        def descargar(relative_path: str):
            try:
                file_path = self._safe_transcription_download_path(relative_path)
                if not file_path.exists() or not file_path.is_file():
                    return jsonify({"ok": False, "mensaje": "La transcripcion solicitada no existe."}), 404
                return send_file(file_path, as_attachment=True, download_name=file_path.name)
            except ValueError as exc:
                return jsonify({"ok": False, "mensaje": str(exc)}), 400
            except Exception as exc:
                self.logger.error("Error descargando transcripcion '%s': %s", relative_path, exc)
                return jsonify({"ok": False, "mensaje": "No se pudo descargar la transcripcion."}), 500

        @app.post("/abrir-audios")
        def abrir_audios():
            return self._open_folder_endpoint(self.paths.audio_dir, "carpeta de audios")

        @app.post("/abrir-transcripciones")
        def abrir_transcripciones():
            return self._open_folder_endpoint(self.paths.transcriptions_dir, "carpeta de transcripciones")

        return app

    def _open_folder_endpoint(self, path: Path, label: str):
        try:
            if os.name != "nt":
                return jsonify({"ok": False, "mensaje": f"Abrir {label} solo esta disponible en Windows."}), 400
            os.startfile(str(path))
            return jsonify({"ok": True, "mensaje": f"Abriendo {label}."})
        except Exception as exc:
            self.logger.error("No se pudo abrir %s: %s", label, exc)
            return jsonify({"ok": False, "mensaje": f"No se pudo abrir {label}."}), 500

    def _safe_transcription_download_path(self, relative_path: str) -> Path:
        secure_relative = self._normalize_download_relative_path(relative_path)
        file_path = (self.paths.transcriptions_dir / secure_relative).resolve()
        self._validate_inside_directory(file_path, self.paths.transcriptions_dir, "Ruta de descarga no valida.")
        return file_path

    def _normalize_download_relative_path(self, value: str) -> Path:
        relative = Path(value.replace("\\", "/"))
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError("Ruta de descarga no valida.")
        sanitized_parts = []
        for part in relative.parts:
            secure_part = secure_filename(part)
            if not secure_part or secure_part != part:
                raise ValueError("Ruta de descarga no valida.")
            sanitized_parts.append(secure_part)
        return Path(*sanitized_parts)

    def _list_audio_files(self):
        files = []
        for path in self.paths.audio_dir.rglob("*.wav"):
            try:
                stat = path.stat()
                relative_path = path.relative_to(self.paths.audio_dir).as_posix()
                relative_parts = path.relative_to(self.paths.audio_dir).parts
                session_name = relative_parts[0] if len(relative_parts) > 1 else "sin_sesion"
                transcription_path = self.transcriptions._build_transcription_path(relative_path)
                files.append(
                    {
                        "filename": path.name,
                        "relative_path": relative_path,
                        "session_name": session_name,
                        "size": self._format_size(stat.st_size),
                        "date": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                        "timestamp": stat.st_mtime,
                        "transcribed": transcription_path.exists(),
                        "download_path": transcription_path.relative_to(self.paths.transcriptions_dir).as_posix() if transcription_path.exists() else "",
                    }
                )
            except OSError as exc:
                self.logger.warning("No se pudo leer metadatos de '%s': %s", path, exc)
        files.sort(key=lambda item: item["timestamp"], reverse=True)
        return files

    def _list_sessions(self):
        sessions = []
        for path in sorted(self.paths.audio_dir.iterdir(), key=lambda item: item.name, reverse=True):
            if path.is_dir():
                wav_count = len(list(path.glob("*.wav")))
                sessions.append({"name": path.name, "wav_count": wav_count})
        return sessions

    @staticmethod
    def _validate_inside_directory(path: Path, base_dir: Path, error_message: str) -> None:
        if path != base_dir and base_dir not in path.parents:
            raise ValueError(error_message)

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
