\# Sign Language Detection 🤟



Real-time ASL detection using PyTorch + MediaPipe + MobileNetV2



\## How it works

\- MediaPipe detects and crops hand region

\- MobileNetV2 classifies the sign

\- Majority voting buffer reduces flickering



\## Run

pip install -r requirements.txt

python realtime.py   # webcam detection

python app.py        # Flask web app

