---
title: StudyMate AI
emoji: 📚
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
---
# StudyMate AI
A single-user classroom prototype. Ask a question, get cited passages or request a revision pack. Use only non-sensitive English text. This repository includes the trained routing weights. No model API key is required.

## Run on Windows
Extract the ZIP, start Docker Desktop and double-click Start.bat. The first build needs internet and several GB of free disk space. Open http://localhost:7860 when ready. The server starts inside Docker. Stop with `docker stop studymate-demo`. To run manually from this directory:

    docker build -t studymate .
    docker run --rm -p 127.0.0.1:7860:7860 studymate

## Demo
1. Choose “What is MPI?” and check the PDC source text below the answer.
2. Click “Prepare me for my exam in 3 days”. Read the tool trace, select a quiz option and show the three-day schedule.
3. Upload a text-based English PDF (5 MB, 40 pages, up to 500 passages). Choose Chat with source. Ask a question using keywords in the document. Check the page number. Remove the PDF to restore PDC notes.
4. Choose a specific tool if automatic routing is incorrect. Each request is independent. The browser resends the selected PDF for each request. No chat memory or saved grades.

## How it works
- app.py converts 17 custom PDC passages or PDF sentences to normalized TF-IDF vectors. NumPy arrays enter FAISS IndexFlatIP. Positive inner product ranks passages. Up to three passages feed Qwen2.5-0.5B-Instruct for answers. Displayed sources are retrieved evidence, not verified entailment.
- router.py scores five letter tokens using the frozen model. train.py fits a rank-4 additive low-rank update on those output rows with 90 labeled prompts in intents.txt. Only routing is tuned, not answer quality. metrics.json records held-out predictions. router.safetensors is a custom adapter loaded by router.py, not a PEFT checkpoint.
- The agent chooses answer, notes, quiz, plan or exam. Exam calls three tools in sequence. Notes extract passages. Quiz masks words with distractors. The timetable assigns passages to 1–14 days (default 3, use digits). This bounded workflow does not run arbitrary code. General requests can include samples from across the chapter.
- Limitations include keyword mismatch, possible model hallucinations, weak distractors and no OCR. Public deployment needs traffic controls and privacy review before real student use.

## Reproduce with Python 3.12 on Linux
Install the CPU torch wheel and requirements as shown in Dockerfile. Run python train.py to overwrite adapter and metrics, then python test_demo.py. Launch with python app.py for local development only. Base weights download from https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct at the revision in router.py. The Docker build caches them for offline inference.

## Publish
Use the files inside this folder at the root of a GitHub repository and a Hugging Face Docker Space. Keep Dockerfile, README.md and router.safetensors at the root. Do not upload passwords or private PDFs. Wait for the Space to build, test the app and copy the actual repo URL and Space URL into the submission. A localhost URL only works on the host computer.
