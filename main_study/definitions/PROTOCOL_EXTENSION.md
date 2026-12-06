
## Extension: mtop_en (EXPLORATORY, 2026-12-01; not part of prereg-v1)

- **Writer:** the same instructions, given to a Claude Sonnet 5.5 subagent with `definitions/inputs/mtop_en.json`.
  That file has 3 train utterances per intent (fewer for 10 intents with under 3), seed 20261130.
- **Automated check:** the same as above (rule 2: sibling contrasts and other intents' names; rule 1: copied phrases
  of 4+ words). It found no copied phrases.
- **Post-edits by the orchestrator:**
  - Rule 2, scope contrasts removed or reworded:
    - `GET_MESSAGE`: "The user wants to see the content, not merely learn the sender's name." was removed.
    - `GET_REMINDER_AMOUNT`: "rather than the content of the reminders themselves" was removed.
    - `HELP_REMINDER`: "instead of expecting the change to happen immediately" was removed.
    - `IS_TRUE_RECIPES`: "not a full recipe" was removed.
  - Rule 2, another intent's name: `START_SHUFFLE_MUSIC` short, "play music" became "play songs".
  - Negations that describe the user's own situation were kept: `CANCEL_CALL`, `CANCEL_MESSAGE`, `DISPREFER`,
    `GET_CATEGORY_EVENT`, `GET_MESSAGE_CONTACT`, `IGNORE_CALL`, `SET_RSVP_NO`.
- **Manual check:** none (as for the frozen datasets).
