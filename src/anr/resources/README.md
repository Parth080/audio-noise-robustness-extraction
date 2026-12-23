# Vendored resources

- `whisper_english_spelling.json`: British-to-American spelling map used by Whisper's English
  text normalizer, which `anr.metrics.normalize_text(text, "en")` applies before scoring.
  Copied unchanged from `normalizer.json` in `openai/whisper-large-v3-turbo` at revision
  `41f01f3f`, under the [Whisper MIT license](LICENSE.whisper). Keeping a local copy lets English
  scoring run offline and keeps it independent of later changes to the Hub repository.
