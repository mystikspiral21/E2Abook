import asyncio
import logging
import os
import re
import shlex
import subprocess
import tempfile
import time
from pathlib import Path
from typing import List, Optional

import edge_tts
from bs4 import BeautifulSoup
import ebooklib
from ebooklib import epub
from pypdf import PdfReader
from tqdm.asyncio import tqdm_asyncio
# requirements.txt must contain:
# edge_tts==7.2.1
# --- Configuration ---
EDGE_TTS_VOICE = "en-US-AndrewNeural"
OUTPUT_FORMAT = "mp3"  # Must be supported by FFmpeg
TEXT_CHUNK_MAX_CHARS = 1100
PAUSE_BETWEEN_CHUNKS_MS = 0  # Will be handled during FFmpeg concat if needed

# --- Concurrency and Retry Settings ---
MAX_CONCURRENT_TASKS = 10
MAX_RETRIES = 2
RETRY_DELAY_SECONDS = 2
TTS_TIMEOUT_SECONDS = 50  # Timeout for individual TTS calls

# --- Setup Logging ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("audiobook_generator.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# --- Exception Handling for edge-tts ---
try:
    from edge_tts import NoAudioReceived
    NO_AUDIO_EXCEPTION_TYPE = NoAudioReceived
except ImportError:
    logger.warning("Could not import edge_tts.NoAudioReceived. Using string matching.")
    NO_AUDIO_EXCEPTION_TYPE = None


# --- Text Extraction Functions ---
def extract_text_from_epub(filepath: Path) -> Optional[str]:
    logger.info(f"Extracting text from EPUB: {filepath.name}")
    try:
        book = epub.read_epub(filepath)
        full_text = []
        for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
            try:
                content_bytes = item.get_content()
                try:
                    content_html = content_bytes.decode('utf-8')
                except UnicodeDecodeError:
                    content_html = content_bytes.decode('latin-1', errors='ignore')

                soup = BeautifulSoup(content_html, 'lxml')
                text_content = '\n\n'.join(
                    p.get_text(strip=True)
                    for p in soup.find_all(['p', 'h1', 'h2', 'h3', 'h4', 'li'])
                )
                if text_content:
                    full_text.append(text_content)
            except Exception as e:
                logger.warning(f"Could not process item {item.get_name()}: {e}")
        logger.info("EPUB extraction complete.")
        return "\n\n".join(full_text) if full_text else None
    except Exception as e:
        logger.error(f"Error reading EPUB file {filepath.name}: {e}")
        return None


def extract_text_from_txt(filepath: Path) -> Optional[str]:
    logger.info(f"Extracting text from TXT: {filepath.name}")
    try:
        encodings = ['utf-8', 'latin-1']
        for enc in encodings:
            try:
                with open(filepath, 'r', encoding=enc) as f:
                    content = f.read()
                return content
            except UnicodeDecodeError:
                continue
        logger.error(f"All encodings failed for {filepath.name}")
        return None
    except Exception as e:
        logger.error(f"Error reading TXT file {filepath.name}: {e}")
        return None


def extract_text_from_pdf(filepath: Path) -> Optional[str]:
    logger.info(f"Extracting text from PDF: {filepath.name} (Quality may vary)")
    full_text = []
    try:
        reader = PdfReader(filepath)
        logger.info(f"PDF has {len(reader.pages)} pages.")
        for i, page in enumerate(reader.pages):
            try:
                page_text = page.extract_text()
                if page_text:
                    full_text.append(page_text.strip())
                else:
                    logger.warning(f"No text extracted from page {i+1}.")
            except Exception as e:
                logger.warning(f"Could not extract text from page {i+1}: {e}")
        logger.info("PDF extraction complete.")
        return "\n\n".join(full_text) if full_text else None
    except Exception as e:
        logger.error(f"Error reading PDF file {filepath.name}: {e}")
        return None


# --- Text Cleaning & Splitting ---
def clean_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def split_text_into_chunks(text: str, max_chars: int = TEXT_CHUNK_MAX_CHARS) -> List[str]:
    logger.info(f"Splitting text into chunks (max ~{max_chars} chars)...")
    if not text:
        return []
    text = clean_text(text)

    # Normalize quotes
    text = text.replace('"', "'").replace("“", "'").replace("”", "'")

    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    current_chunk = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        if len(current_chunk) + len(sentence) + 1 > max_chars and current_chunk:
            chunks.append(current_chunk.strip())
            current_chunk = sentence + " "
        elif len(sentence) > max_chars:
            if current_chunk:
                chunks.append(current_chunk.strip())
            # Split long sentence
            for i in range(0, len(sentence), max_chars):
                chunks.append(sentence[i:i+max_chars].strip())
            current_chunk = ""
        else:
            current_chunk += sentence + " "

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    # Final cleanup
    final_chunks = [chunk for chunk in chunks if chunk]
    logger.info(f"Split into {len(final_chunks)} non-empty chunks.")
    return final_chunks


# --- Async TTS with Retries and Timeout ---
async def text_to_speech_edge_with_retries(
    text_chunk: str,
    output_mp3_path: Path,
    voice: str = EDGE_TTS_VOICE,
    retries: int = MAX_RETRIES,
    delay: int = RETRY_DELAY_SECONDS
) -> bool:
    attempts = 0
    while attempts <= retries:
        attempts += 1
        try:
            communicate = edge_tts.Communicate(text_chunk, voice)
            await asyncio.wait_for(communicate.save(str(output_mp3_path)), timeout=TTS_TIMEOUT_SECONDS)

            if output_mp3_path.is_file() and output_mp3_path.stat().st_size > 100:
                if attempts > 1:
                    logger.info(f"Success after {attempts} attempts for chunk: '{text_chunk[:50]}...'")
                return True
            else:
                if output_mp3_path.is_file():
                    output_mp3_path.unlink(missing_ok=True)
                raise ValueError("Generated file is missing or too small.")

        except asyncio.TimeoutError:
            logger.warning(f"TTS timed out after {TTS_TIMEOUT_SECONDS}s for chunk: '{text_chunk[:50]}...'")
        except Exception as e:
            is_no_audio = False
            if NO_AUDIO_EXCEPTION_TYPE and isinstance(e, NO_AUDIO_EXCEPTION_TYPE):
                is_no_audio = True
                err_type = "NoAudioReceived"
            elif "NoAudioReceived" in str(e) or "no audio was received" in str(e).lower():
                is_no_audio = True
                err_type = "NoAudioReceived (string match)"
            else:
                err_type = type(e).__name__

            logger.warning(f"Attempt {attempts}/{retries+1} failed: {err_type}: {e}")

        if attempts > retries:
            logger.error(f"Max retries reached for chunk: '{text_chunk[:50]}...'")
            return False

        await asyncio.sleep(delay)

    return False


# --- Async Chunk Generation with Progress Bar ---
async def generate_all_chunks_async(
    chunks_to_process: List[str],
    temp_dir: Path,
    semaphore: asyncio.Semaphore
) -> List[Path]:
    logger.info(f"\n--- Starting TTS Synthesis (concurrency: {MAX_CONCURRENT_TASKS}) ---")
    tasks = []

    async def process_chunk(index: int, chunk: str, output_path: Path):
        async with semaphore:
            success = await text_to_speech_edge_with_retries(chunk, output_path)
            if success:
                return output_path
            return None

    for i, chunk in enumerate(chunks_to_process):
        if not chunk.strip():
            logger.info(f"Skipping empty chunk {i}")
            continue
        chunk_path = temp_dir / f"chunk_{i:05d}.mp3"
        tasks.append(
            process_chunk(i, chunk, chunk_path)
        )

    results = await tqdm_asyncio.gather(
        *tasks,
        desc="🔊 Generating audio chunks",
        total=len(tasks)
    )

    successful_files = [r for r in results if r is not None]
    logger.info(f"\n--- TTS Complete: {len(successful_files)}/{len(chunks_to_process)} chunks successful ---")
    return successful_files


# --- Generate Silence with FFmpeg ---
def generate_silence_file(output_path: Path, duration_ms: int):
    """Generate a silent MP3 file of given duration using FFmpeg."""
    duration_sec = duration_ms / 1000.0
    cmd = [
        "ffmpeg",
        "-f", "lavfi",
        "-i", "anullsrc=r=24000:cl=mono",  # 24kHz mono silence
        "-t", str(duration_sec),
        "-q:a", "2",  # High quality MP3 (VBR)
        "-y",  # Overwrite output
        str(output_path)
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        logger.debug(f"Silence file generated: {output_path}")
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to generate silence file: {e.stderr}")
        raise


# --- Audio Assembly with FFmpeg (Memory Efficient) ---
def assemble_audio_ffmpeg(chunk_files: List[Path], output_path: Path, pause_ms: int = 0):
    """
    Assembles audio chunks using FFmpeg to avoid memory issues.
    If pause_ms > 0, it will be added as silence between files.
    """
    logger.info(f"\n--- Assembling {len(chunk_files)} chunks with FFmpeg ---")

    if pause_ms > 0:
        # Create temporary chunks with silence
        temp_dir = Path(tempfile.mkdtemp(prefix="audiobook_pause_"))
        new_chunk_files = []
        try:
            silence_path = temp_dir / "silence.mp3"
            generate_silence_file(silence_path, pause_ms)

            for i, chunk in enumerate(chunk_files):
                new_chunk_files.append(chunk)
                if i < len(chunk_files) - 1:
                    new_chunk_files.append(silence_path)

            _run_ffmpeg_concat(new_chunk_files, output_path)
        finally:
            # Cleanup temp dir
            import shutil
            shutil.rmtree(temp_dir, ignore_errors=True)
    else:
        _run_ffmpeg_concat(chunk_files, output_path)


def _run_ffmpeg_concat(chunk_files: List[Path], output_path: Path):
    """Internal: Run FFmpeg concat demuxer."""
    list_file = tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt")
    try:
        for chunk in chunk_files:
            # Use absolute path and shell-escape
            abs_path = shlex.quote(str(chunk.resolve()))
            list_file.write(f"file {abs_path}\n")
        list_file.close()

        cmd = [
            "ffmpeg",
            "-f", "concat",
            "-safe", "0",
            "-i", list_file.name,
            "-c", "copy",  # No re-encoding
            "-y",  # Overwrite output
            str(output_path)
        ]

        logger.info("Running FFmpeg command...")
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1
        )

        # Stream FFmpeg output for real-time progress
        for line in process.stdout:
            line = line.strip()
            if line:
                if "time=" in line:
                    print(f"  [FFmpeg] {line}", end="\r")
                elif "error" in line.lower():
                    logger.error(f"FFmpeg error: {line}")
                else:
                    logger.debug(f"FFmpeg: {line}")

        if process.wait() != 0:
            raise RuntimeError("FFmpeg failed with exit code")

        print()  # New line after progress
        logger.info(f"✅ Final audio saved to {output_path}")
    except Exception as e:
        logger.error(f"FFmpeg assembly failed: {e}")
        raise
    finally:
        try:
            os.unlink(list_file.name)
        except:
            pass


# --- Main Function ---
def create_audiobook(ebook_path_str: str, output_path_str: str):
    print(" Starting audiobook generation...")    
    start_time = time.time()
    ebook_path = Path(ebook_path_str)
    output_path = Path(output_path_str)

    # --- Input Validation ---
    if not ebook_path.is_file():
        logger.error(f"Input ebook file not found: '{ebook_path}'")
        return

    if output_path.exists():
        logger.warning(f"Output file already exists. Will be overwritten: {output_path}")

    # --- Text Extraction ---
    ext = ebook_path.suffix.lower()
    raw_text: Optional[str] = None
    if ext == '.epub':
        raw_text = extract_text_from_epub(ebook_path)
    elif ext == '.txt':
        raw_text = extract_text_from_txt(ebook_path)
    elif ext == '.pdf':
        raw_text = extract_text_from_pdf(ebook_path)
    else:
        logger.error(f"Unsupported file type '{ext}'. Supported: .epub, .txt, .pdf")
        return

    if not raw_text:
        logger.error("No text could be extracted from the input file.")
        return

    # --- Text Processing ---
    text_chunks = split_text_into_chunks(raw_text, max_chars=TEXT_CHUNK_MAX_CHARS)
    if not text_chunks:
        logger.error("Text extracted, but splitting resulted in no processable chunks.")
        return

    # --- Async TTS Generation ---
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_dir_path = Path(temp_dir)
        semaphore = asyncio.Semaphore(MAX_CONCURRENT_TASKS)

        try:
            successful_chunk_files = asyncio.run(
                generate_all_chunks_async(text_chunks, temp_dir_path, semaphore)
            )
        except Exception as e:
            logger.error(f"TTS generation failed: {e}")
            return

        if not successful_chunk_files:
            logger.error("No audio chunks were successfully generated.")
            return

        # --- Audio Assembly ---
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            assemble_audio_ffmpeg(successful_chunk_files, output_path, pause_ms=PAUSE_BETWEEN_CHUNKS_MS)
        except Exception as e:
            logger.error(f"Audio assembly failed: {e}")
            return

    # --- Final Summary ---
    end_time = time.time()
    logger.info("-" * 50)
    logger.info("🎉 Audiobook creation complete!")
    logger.info(f"Output file: {output_path}")
    logger.info(f"Total processing time: {end_time - start_time:.2f} seconds")
    logger.info(f"Chunks: {len(successful_chunk_files)} / {len(text_chunks)} successful")
    logger.info("-" * 50)


# --- Main Execution ---
if __name__ == "__main__":
    INPUT_EBOOK_FILE = "/home/benji/Music/TOaudio/08theguardian.epub"
    OUTPUT_AUDIOBOOK_FILE = "/home/benji/Music/audiobooks/08theguardian_audio.mp3"

    create_audiobook(INPUT_EBOOK_FILE, OUTPUT_AUDIOBOOK_FILE)
