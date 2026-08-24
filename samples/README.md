# Sample Audio

This repository does not commit caller audio. For a smoke test, use any short public-domain WAV file with speech, or export a 3-5 second clip from Mozilla Common Voice.

Example request:

```bash
curl -X POST http://localhost:8000/analyze \
  -F "contact_id=demo-contact" \
  -F "file=@/path/to/sample.wav;type=audio/wav"
```
