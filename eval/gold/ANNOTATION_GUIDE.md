# Annotation guide: same-story headline labels

This is a working draft for the project owner to review and edit before labeling. Label the
specific event reported by the headline, not the general subject or topic.

## Core rule

Two headlines are the same story if and only if they report the same specific real-world event
or development. A follow-up about that same incident remains in the story. A different incident
of the same kind is a different story. When the evidence does not support a reliable decision,
mark the story or pair ambiguous instead of guessing.

## Cases

- **Follow-ups:** Keep reports of the same incident together as it develops, including arrest,
  investigation, court, rescue, or official-response updates that clearly refer to it.
- **Evolving counts:** Changing casualty, damage, vote, or other counts do not create a new story
  when the underlying event is the same.
- **Live blogs:** Keep updates about one identifiable event together. If a live blog covers
  several unrelated events, split those headlines into their respective stories or mark the
  roundup ambiguous.
- **Opinion and analysis:** A viewpoint or analysis is not a new event. Group it only when its
  headline clearly concerns the same specific event; broad commentary about a topic is not a
  match.
- **Roundups and briefings:** Mark multi-event summaries as `roundup`. They are kept in the
  annotation file for completeness but excluded from pair generation.
- **Reposted wire copy:** Headlines that repeat or lightly rewrite a wire report about the same
  event belong to the same story, even when the outlet or wording differs.
- **Same topic, different event:** Separate unrelated events of the same type, even if they share
  a person, place, policy, or subject.
- **Insufficient detail:** If two headlines could refer to the same event but the text does not
  establish that, mark the story ambiguous and leave a note outside the machine-readable labels.

## Using the tool

Annotate the snapshot once at story level. You may move one headline, split it off, merge stories,
mark a story ambiguous, or mark it as a roundup. The baseline clusters are only a navigation
starting point; their order is shuffled and scores are hidden. After completing the first pass,
export `stories.jsonl` and wait 3-7 days before the independent pair relabel. Do not consult the
first-pass pair labels while relabeling.

The owner is responsible for the final rules and for documenting any edits to this draft.
