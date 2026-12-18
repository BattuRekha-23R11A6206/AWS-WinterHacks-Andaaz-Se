# Andaaz Se

> Turn Amma's "konchem" into a recipe anyone can follow.

Our mothers and grandmothers cook by feel (*andaaz se*): "a little jaggery", "until the syrup looks like this". Andaaz Se takes a video of a home cook talking naturally in any of 10 Indian languages and turns it into a step-by-step recipe for a first-timer. Every vague moment is matched to a photo from the video, and anything the app can't work out becomes a short list of questions to ask the cook.

Built for **WeMakeDevs Winter Hacks 2026** (with AWS), for the festive season, when families make Sankranti and winter sweets.

## How it works
1. Upload a cooking video and pick the language
2. **Amazon Transcribe** turns speech into text with timestamps
3. **Amazon Bedrock** writes the recipe and finds the vague cues
4. Frames from those moments are analysed by a Bedrock vision model to estimate amounts
5. Unclear moments become **"Ask Amma"** questions; her voice answers complete the recipe

## AWS services
Amazon Transcribe · Amazon Bedrock (Strands Agents) · Amazon S3 · AWS Lambda · Amazon DynamoDB · AWS Amplify

## Project structure
```
pipeline/   Python script that runs the full AI pipeline locally (start here)
backend/    Lambda functions used by the web app
frontend/   React + Vite web app (hosted on AWS Amplify)
docs/       Team notes and contribution guide
```

## Run the pipeline locally
```
cd pipeline
pip install -r requirements.txt
aws configure            # your own IAM user keys, region us-east-1
python pipeline_test.py your_video.mp4 --bucket <unique-bucket-name> --lang te-IN
```
Also needs `ffmpeg` installed.

## Team
- **Rekha Battu**: idea, system design, AI pipeline (Transcribe + Bedrock + agent)
- **Purnashish Atroliya**: frontend, cook-along mode, Amplify deployment
- **Pravalika**: "Ask Amma" voice-answer loop, recording quality check, AWS setup
