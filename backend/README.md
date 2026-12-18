# Backend (Lambda functions)

Planned functions:
- `start_job`: receives the uploaded video's S3 key, starts the Transcribe job
- `job_status`: checks Transcribe status; when done, calls Bedrock to build the recipe
- `decode_cue`: analyses a frame for one vague moment
- `ask_amma_answer`: transcribes the cook's voice answer and merges it into the recipe

Code lives here once we move it from `pipeline/` (Saturday).
