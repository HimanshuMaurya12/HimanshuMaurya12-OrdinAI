import os
import json
import uuid
import re
import requests
import mimetypes
import urllib3
from typing import List, Optional
from urllib.parse import urlparse, urljoin, parse_qs
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http import models
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from bs4 import BeautifulSoup
from datetime import datetime, timezone

from ordinai.chunking import locate
from ordinai.corpus import make_doc_id

# Use the universal partition instead of partition_pdf
from unstructured.partition.auto import partition 

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
load_dotenv()

# Google Drive paths (override with ORDINAI_RAW_DIR / ORDINAI_CLEANED_DIR)
RAW_DIR = os.path.expanduser(os.getenv(
    "ORDINAI_RAW_DIR",
    "~/Library/CloudStorage/GoogleDrive-himanshumauryaa12@gmail.com/My Drive/OrdinAI_Raw_Data"))
CLEANED_DIR = os.path.expanduser(os.getenv(
    "ORDINAI_CLEANED_DIR",
    "~/Library/CloudStorage/GoogleDrive-himanshumauryaa12@gmail.com/My Drive/OrdinAI_Cleaned_JSONs"))

# unstructured partition strategy. v1 used "fast", which does no OCR, so
# scanned PDFs produced little or no text. "auto" keeps "fast" and retries
# with "ocr_only" when a PDF yields fewer than MIN_CHARS_PER_PAGE characters
# per page. "hi_res" / "ocr_only" need unstructured's PDF extras and tesseract.
PARSE_STRATEGY = os.getenv("ORDINAI_PARSE_STRATEGY", "auto")
MIN_CHARS_PER_PAGE = int(os.getenv("ORDINAI_MIN_CHARS_PER_PAGE", "200"))
COLLECTION = os.getenv("ORDINAI_INGEST_COLLECTION", "ordinai_finance")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(CLEANED_DIR, exist_ok=True)

REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) OrdinAI/1.0"
}


def _determine_extension(content_type: str, url: str) -> str:
    content_type = content_type.split(";")[0].lower().strip()
    if "application/pdf" in content_type:
        return ".pdf"
    if "text/html" in content_type:
        return ".html"
    ext = os.path.splitext(urlparse(url).path)[1].lower()
    if ext:
        return ext
    return mimetypes.guess_extension(content_type) or ".txt"


def _download_to_raw_dir(url: str) -> tuple[str, str]:
    try:
        response = requests.get(url, stream=True, timeout=60, verify=False, headers=REQUEST_HEADERS)
        response.raise_for_status()
    except Exception as e:
        raise ValueError(f"Failed to fetch URL: {e}")

    content_type = response.headers.get("Content-Type", "")
    filename = os.path.basename(urlparse(url).path)
    ext = _determine_extension(content_type, url)

    if not filename:
        filename = f"document_{uuid.uuid4().hex[:8]}{ext}"
    elif not filename.lower().endswith(ext):
        filename = f"{filename}{ext}"

    raw_path = os.path.join(RAW_DIR, filename)
    print(f"⬇️ Downloading as {ext.upper()} to {raw_path}...")

    with open(raw_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=1024):
            if chunk:
                f.write(chunk)

    return raw_path, filename


def _partition_text(path: str, strategy: str) -> tuple[str, int]:
    try:
        elements = partition(filename=path, strategy=strategy)
    except Exception:
        elements = partition(filename=path)
    pages = {getattr(el.metadata, "page_number", None) for el in elements}
    pages.discard(None)
    text = "\n\n".join([str(el).strip() for el in elements if str(el).strip()]).strip()
    return text, max(1, len(pages))


def _extract_with_unstructured(path: str) -> str:
    strategy = PARSE_STRATEGY
    print(f"⚙️ Extracting text with Unstructured (strategy={strategy})...")
    if strategy != "auto":
        return _partition_text(path, strategy)[0]
    text, n_pages = _partition_text(path, "fast")
    if path.lower().endswith(".pdf") and len(text) / n_pages < MIN_CHARS_PER_PAGE:
        print(f"🔍 Only {len(text)} chars over {n_pages} page(s); retrying with OCR...")
        try:
            ocr_text, _ = _partition_text(path, "ocr_only")
            if len(ocr_text) > len(text):
                return ocr_text
        except Exception as e:
            print(f"⚠️ OCR failed ({e}); keeping the fast-strategy text.")
    return text


def _extract_visible_html_text(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        html = f.read()
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    return "\n".join(lines).strip()


def _find_embedded_document_urls(html_path: str, page_url: str) -> List[str]:
    with open(html_path, "r", encoding="utf-8", errors="ignore") as f:
        html = f.read()
    soup = BeautifulSoup(html, "html.parser")

    candidates: List[str] = []

    def add_url(raw_url: Optional[str]) -> None:
        if not raw_url:
            return
        resolved = urljoin(page_url, raw_url.strip())
        if not resolved:
            return
        candidates.append(resolved)
        parsed = urlparse(resolved)
        params = parse_qs(parsed.query)
        for key in ("file", "url", "doc", "document"):
            for linked in params.get(key, []):
                if linked:
                    candidates.append(urljoin(page_url, linked))

    for tag, attr in (("iframe", "src"), ("embed", "src"), ("object", "data"), ("a", "href")):
        for element in soup.find_all(tag):
            add_url(element.get(attr))

    filtered: List[str] = []
    seen = set()
    for candidate in candidates:
        lc = candidate.lower()
        is_document = lc.endswith(".pdf") or ".pdf?" in lc or "/attachdocs/" in lc
        if is_document and candidate not in seen:
            seen.add(candidate)
            filtered.append(candidate)
    return filtered


def ingest_new_document(url: str) -> None:
    print(f"🚀 Starting End-to-End Ingestion for: {url}")

    # 1. Download the requested URL
    raw_path, filename = _download_to_raw_dir(url)
    ext = os.path.splitext(filename)[1].lower()

    # 2. Extract text from downloaded file
    full_text = _extract_with_unstructured(raw_path)

    # If HTML is a shell page (common on regulator websites), follow embedded document links.
    if ext == ".html":
        html_text = _extract_visible_html_text(raw_path)
        if not full_text and html_text:
            full_text = html_text

        embedded_urls = _find_embedded_document_urls(raw_path, url)
        if embedded_urls and len(full_text) < 1200:
            print("🔎 HTML appears to embed a document. Trying embedded links...")
            for embedded_url in embedded_urls:
                try:
                    embedded_path, embedded_filename = _download_to_raw_dir(embedded_url)
                    embedded_text = _extract_with_unstructured(embedded_path)
                    embedded_ext = os.path.splitext(embedded_filename)[1].lower()
                    if embedded_text and (embedded_ext == ".pdf" or len(embedded_text) >= 1200):
                        full_text = embedded_text
                        filename = embedded_filename
                        print(f"✅ Extracted from embedded file: {embedded_filename}")
                        break
                except Exception as e:
                    print(f"⚠️ Skipping embedded URL due to error: {e}")

        if len(full_text) < 50 and html_text:
            full_text = html_text

    if not full_text:
        raise ValueError(f"No extractable text found in {filename}")
    
    # Save Backup JSON
    # Replace the actual extension with .json for the backup
    json_filename = os.path.splitext(filename)[0] + '.json'
    json_path = os.path.join(CLEANED_DIR, json_filename)
    
    with open(json_path, 'w', encoding='utf-8') as f:
        # source_url / retrieved_at feed the corpus manifest (ordinai/corpus.py)
        json.dump([{"text": full_text, "source_url": url,
                    "retrieved_at": datetime.now(timezone.utc).isoformat()}], f, ensure_ascii=False)
        
    # 3. Chunking
    print("✂️ Chunking Parent and Child nodes...")
    parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    
    parent_chunks = parent_splitter.split_text(full_text)
    parent_spans = locate(full_text, parent_chunks, 200)
    doc_id = make_doc_id(filename)
    
    # 4. Embed & Upload
    print("🧠 Embedding on M2 Chip and Uploading to Qdrant...")
    embedder = SentenceTransformer('BAAI/bge-large-en-v1.5', device='cpu')
    qdrant = QdrantClient(url=os.getenv("QDRANT_URL"), api_key=os.getenv("QDRANT_API_KEY"))
    
    vectors: List[List[float]] = []
    payloads: List[dict] = []
    ids: List[str] = []
    
    try:
        for p_id, p_text in enumerate(parent_chunks):
            p_start, p_end = parent_spans[p_id]
            child_chunks = child_splitter.split_text(p_text)
            child_spans = locate(p_text, child_chunks, 50, base=p_start)
            for c_id, c_text in enumerate(child_chunks):
                vector = embedder.encode(c_text).tolist()
                payload = {
                    "source_file": filename,
                    "child_text": c_text,
                    "parent_text": p_text,
                    "chunk_id": f"{filename}_p{p_id}_c{c_id}",
                    # added in v0.2: offsets into the cleaned JSON text, for evaluation
                    "doc_id": doc_id,
                    "parent_id": f"{filename}_p{p_id}",
                    "start": child_spans[c_id][0],
                    "end": child_spans[c_id][1],
                    "parent_start": p_start,
                    "parent_end": p_end,
                    "source_url": url,
                }
                vectors.append(vector)
                payloads.append(payload)
                ids.append(str(uuid.uuid4()))

        if vectors:
            qdrant.upsert(
                collection_name=COLLECTION,
                points=models.Batch(ids=ids, vectors=vectors, payloads=payloads),
            )
        else:
            raise ValueError(f"No chunks produced from extracted text in {filename}")
    finally:
        qdrant.close()
    print(f"✅ SUCCESS! {filename} is now searchable in OrdinAI.")

if __name__ == "__main__":
    # Testing with the HTML link provided
    test_url = "https://www.sebi.gov.in/legal/master-circulars/jan-2026/master-circular-for-framework-on-social-stock-exchange-_99166.html"
    ingest_new_document(test_url)
