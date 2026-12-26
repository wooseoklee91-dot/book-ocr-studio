# Book OCR Studio (Local Web App · OpenVINO · EPUB)

Colab GPU 제한 없이 **내 PC(Intel Core Ultra / 멀티코어 CPU + OpenVINO)** 에서 크롬 캡처 PDF(`*_image.pdf`)를 **구조화 PDF(북마크 전용) · 반응형 EPUB3 · Markdown**으로 변환하는 모던 로컬 웹앱입니다.

- **검은 DOS 창 없음** (`launch_studio.pyw` + 바탕화면 아이콘)
- **GitHub 보관 & 원클릭 동기화** (웹앱 좌측 하단 `↻ GitHub 동기화` 버튼으로 언제든 최신 코드 반영)
- **크롬 확장 프로그램 직통 연동** ([chrome-auto-ocr-pdf](https://github.com/wooseoklee91-dot/chrome-auto-ocr-pdf)에서 `⚡ 로컬 Studio로 바로 보내기` 클릭 시 자동 업로드 & 진행 화면 오픈)

## 주요 기능 (4단계 워크플로우)

1. **양면 → 단면 병렬 자르기**: `40 DPI` 여백 탐색 + 본문 기준 빈 흰 페이지/뷰어 진행 바 자동 제거
2. **멀티프로세스 병렬 OCR**: `RapidOCR (PP-OCRv5 Korean Mobile)` + **Intel OpenVINO** 우선(ONNX 자동 폴백), 청크 단위 체크포인트 자동 저장 & 이어하기
3. **인터랙티브 스트럭처링 스튜디오**:
   - 실제 글자 높이(`bbox`) + 번호 규칙으로 1차 계층(`L1/L2/L3`) 자동 분리
   - **무료 제미나이(`Shift+Alt+G`) 검토 바**: `프롬프트 복사` → 제미나이 답변 JSON 붙여넣기 → **1~2초 만에 PDF · EPUB · MD 재조립** (`level: 0` 노이즈 제거 지원)
   - 웹에서 `L1 / L2 / L3 / ✕` 버튼 클릭으로 즉시 목차 수정
   - `kiwipiepy` 한국어 형태소 기반 줄바꿈 단어 복원(`사랑한다\n고` → `사랑한다고`) & 띄어쓰기 교정
4. **3종 파일 생성 (`Downloads\AutoOCR_Output\<책이름>\`)**:
   - `*_structured.pdf` — 접기/펼치기 계층 북마크 전용 (삼성노트 · 굿노트 · Google Drive 자동 OCR 완벽 호환)
   - `*.epub` — 비율 유지 SVG 표지 + 중첩 목차 + 다크모드/폰/태블릿/E-ink 반응형 CSS
   - `*.md` — ChatGPT · Gemini · Claude · NotebookLM · Notion · Obsidian용 정리 본문

## 실행 및 새 PC 설치 방법

- **원클릭 설치 (권장)**: [Fourons Hub 설치 가이드](https://fourons-hub.pages.dev/book-ocr-guide.html)에서 **`BookOCR-Studio-Installer.zip`**을 받아 `BookOCR-Studio-설치.bat`을 더블클릭하거나 PowerShell에 아래 한 줄을 실행하세요.
  ```powershell
  irm https://raw.githubusercontent.com/wooseoklee91-dot/book-ocr-studio/main/setup_windows.ps1 | iex
  ```
- **바탕화면 `Book OCR Studio` 아이콘 더블클릭** (브라우저가 자동으로 열립니다!)
- **수동 설치**:
  ```powershell
  git clone https://github.com/wooseoklee91-dot/book-ocr-studio.git
  cd book-ocr-studio
  python -m venv .venv
  .venv\Scripts\python.exe -m pip install -r requirements.txt
  .venv\Scripts\python.exe -B install_autostart.py
  .venv\Scripts\pythonw.exe launch_studio.pyw
  ```
