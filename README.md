# DentImage Viewer (순수 Python + PyQt5 고속 치과 영상 뷰어)

덴트웹(DentWeb)에서 환자를 선택(리스트박스 더블클릭)하면 자동으로 환자 정보를 감지하여, Will-Master DICOM 서버(`\\DENTRI_SERVER\Dicom`)의 영상을 **초고속으로 조회·비교·측정·촬영**하는 **단일 네이티브 Windows 데스크톱 앱**입니다.

> **핵심 아키텍처**: 웹 서버/브라우저 분리 없이 **Python + PyQt5 단일 프로세스**로 동작합니다. `numpy` DICOM/CT 배열을 메모리에서 곧바로 `QImage`로 Zero-Copy 렌더링하여 2D/3D CT 스크롤 지연을 최소화합니다.

---

## 주요 기능

- **덴트웹 실시간 자동연동 (`QThread` + Windows UI Automation)**
  - 상단 환자 배지, 차트번호 검색, `자동연동` ON/OFF 토글, `Will-Master 열기` 버튼
- **5개 모달리티 탭**: `파노라마` / `세팔로` / `구강센서` / `구강카메라` / `CT`
- **2D 네이티브 고속 뷰어 (`ui/viewer_2d.py`)**
  - 이동(Pan), 확대(Zoom), 실시간 LUT 명암(W/L), 맞춤(Fit), 좌/우 회전, 좌우/상하 반전, 흑백반전, OpenCV 선명화, 초기화
  - **2분할 비교** (QSplitter)
  - 주석 & 실제 `mm` 측정 (자유선, 직선, 화살표, 원, `PixelSpacing` 거리 mm, 각도°, 4색 팔레트, 취소, 선초기화)
- **구강센서 18칸 치식 배열 (`ui/fmx_widget.py`)**
  - 하단 썸네일을 드래그해 18칸 치식 슬롯에 배치, 클릭 회전/반전 저장, 더블클릭 단독 확대 보기
- **구강카메라 라이브 촬영 (`ui/camera_dialog.py`)**
  - OpenCV DirectShow(`cv2.CAP_DSHOW`) 30fps 실시간 프리뷰 + `Space` 키 즉시 촬영 저장 (로컬 JPG + 옵션 DICOM 서버 저장 + `WillCamera 열기`)
- **3D CT 네이티브 뷰어 (`ui/ct_widget.py`)**
  - `CT3D` JPEG Lossless 400~450장 멀티스레드 병렬 로딩 + **로컬 `.npy` 메모리맵 캐시(재오픈 ~50ms)**
  - **MPR 3단면** (관상면·시상면·횡단면, 휠 스크롤, 십자선 클릭 연동, 치과 HU 프리셋, WW/WL)
  - **덴탈 모드** (횡단면 악궁 곡선 드래그 편집 + 가로단면 -1/현재/+1 + Curved 파노라마 두께 10/20/30mm)

---

## 폴더 구조

```text
C:\Dropbox\app_theme\image_viewer\
├── .cursorrules              # Cursor AI용 프로젝트 컨텍스트 및 규칙
├── config.json               # 로컬 환경 설정 (DICOM 경로, 덴트웹 컨트롤 ID 등)
├── config.example.json       # 설정 템플릿
├── requirements.txt          # Python 의존성
├── main.py                   # 단일 진입점 (PyQt5 QApplication)
├── run_viewer.bat            # 원클릭 실행 (콘솔 창 없이 네이티브 앱 실행)
├── run_dentweb_inspector.bat # 덴트웹 왼쪽 위 컨트롤 탐색 도구 (최초 1회)
├── core/
│   ├── config.py             # 설정 및 %LOCALAPPDATA%\DentImageViewer 캐시 경로
│   ├── dicom_engine.py       # DICOM 병렬 스캔 + 로컬 캐시 + CT3D memmap + NumPy 슬라이싱
│   ├── dentweb_watcher.py    # QThread 덴트웹 UI Automation 감시
│   ├── fmx_store.py          # 18칸 치식 배치 및 회전/반전 상태 저장
│   ├── camera_engine.py      # OpenCV USB 구강카메라 캡처 및 JPG/DICOM 저장
│   └── willmaster_bridge.py  # Will-Master / WillCamera 실행
├── ui/
│   ├── theme.py              # 다크 네이비 QSS & Zero-Copy numpy_to_qimage
│   ├── main_window.py        # 메인 윈도우 (헤더, 5개 탭, 좌측 툴바)
│   ├── viewer_2d.py          # 2D QPainter 뷰어 + 2분할 비교 + 측정/주석
│   ├── fmx_widget.py         # 구강센서 18칸 치식 배열 위젯
│   ├── camera_dialog.py      # OpenCV 라이브 구강카메라 촬영 다이얼로그
│   └── ct_widget.py          # Zero-Copy CT MPR 3단면 + 덴탈 악궁 모드
└── tools/
    └── inspect_dentweb.py    # 덴트웹 컨트롤 ID 탐색 스크립트
```

---

## 실행 & 빌드 방법

### 1. 덴트웹 컨트롤 확인 (최초 1회)
덴트웹에 테스트 환자를 열어둔 상태에서 `run_dentweb_inspector.bat`를 실행하여, 왼쪽 위 차트번호/환자명 컨트롤의 `AutoId`를 `config.json`에 입력하면 자동연동 정확도가 100%가 됩니다.

### 2. 뷰어 실행
- `run_viewer.bat` 더블클릭 (또는 터미널에서 `python main.py`)

### 3. 단일 실행파일(`.exe`) 빌드 (원내 체어 PC 배포용)
```powershell
pip install pyinstaller
pyinstaller --noconfirm --windowed --name DentImageViewer main.py
```
