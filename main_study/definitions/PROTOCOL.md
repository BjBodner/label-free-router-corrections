# Definition-writing protocol (frozen)

- **Writer:** Claude Sonnet 5.5 (`claude-sonnet-5-5`), run as a Claude Code subagent on 2026-11-30. There was one subagent per dataset, each given the same instructions.
- **Input** (`definitions/inputs/<dataset>.json`): the intent id, its rendered name, and 3 training utterances per intent, drawn with seed 20261130. The writer never saw test data.
- **Output:** two definitions per intent.
  - `short`: one sentence of 8–20 words, starting "The user ...".
  - `long`: 2–4 sentences of 40–80 words, covering what the user wants, typical situations and phrasings, and the intent's scope.
- **Rules given to the writer:**
  1. Do not copy or quote the example utterances.
  2. Do not mention another intent's name, and do not write "not X" contrasts.
  3. Write plain third-person English with no markdown.
  4. Use the same style for every intent, and skip none.
- **Post-edits by the orchestrator (before freeze), logged here.** An automated check covered rule 2 (sibling contrasts and other intents' names) and rule 1 (copied phrases of 4+ words). It flagged the clauses below, which were removed or reworded. Words describing the user's own situation ("the card has not arrived") were kept.
  - Rule 2, scope contrasts removed (each clause replaced by "."):
    - `clinc150/accept_reservations`: "rather than making or changing a booking"
    - `clinc150/apr`: "rather than other account details"
    - `clinc150/bill_balance`: "rather than payment dates"
    - `clinc150/bill_due`: "rather than paying them"
    - `clinc150/calendar_update`: "rather than viewing them"
    - `clinc150/cancel_reservation`: "not creating new ones"
    - `clinc150/credit_score`: "rather than advice for changing it"
    - `clinc150/meal_suggestion`: "rather than a precise recipe"
    - `hwu64/alarm_remove`: "and does not include creating new ones or listing them"
    - `hwu64/iot_hue_lightchange`: "rather than their power or brightness"
    - `hwu64/audio_volume_down`: "that stops short of silencing the device entirely"
    - `massive_en/cooking_query`: "rather than step-by-step instructions for one named dish"
    - `massive_en/general_quirky`: "rather than a factual lookup"
  - Rule 2, contrasts reworded:
    - `clinc150/damaged_card`: "new card" (another intent's name) became "replacement", and "not loss or theft" was dropped.
    - `hwu64/music_settings`: "rather than choosing what to play or changing the volume" became "such as turning shuffle or repeat on and off for the current queue or playlist", which keeps the text at 40+ words.
    - `massive_en/audio_volume_mute`: "as opposed to merely lowering it a little" became "until the user asks for it again".
  - Rule 1, copied example phrases reworded:
    - `hwu64/audio_volume_down`: "lower, reduce, or cut down the volume" became "lower or reduce the volume".
    - `hwu64/iot_cleaning`: "switch on the vacuum cleaner" became "start the vacuum".
- **Manual check:** Benjy checks a seeded 10% sample per dataset, plus every intent the writer flagged as uncertain (`definitions/manual_check.md`). Corrections are logged below, then the files are frozen: their sha256 goes in `prereg/FROZEN.sha256`, and the commit is tagged `prereg-v1`.

## Manual-check corrections

None. On 2026-12-01 Benjy accepted all 351 definitions as drafted ("keep as is and continue") and waived the
planned 10% manual check. The definitions were frozen unchanged at `prereg-v1`. This is a deviation from
the proposal, which planned the check; it is reported as a limitation. The uncertain intents the writer
flagged are still listed in `manual_check.md` for readers. Some BANKING77 definitions follow noisy training
examples: for example, `get_physical_card` reads as being about PIN delivery.
