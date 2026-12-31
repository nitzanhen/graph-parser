# Graph parser

A model that reads a picture of a graph (vertices and edges) and outputs its structure. The main goal is for the user to learn computer vision and ML; there is no deadline.

**Read [SPEC.md](SPEC.md) before designing or writing code.** It holds the scope, the generator design, the metrics, the models and the order of work.

## Rules

- **Never commit unless the user explicitly asks**, and do not offer to.
- Do not edit `README.md`. It is the user's own.
- Do not write to `data/train`, `data/val` or `data/test` unless the user explicitly asks. Experiments go to `data/temp`.

## Working with the user

- They have a mathematical background and know Python and NumPy well, but are new to ML, computer vision and image processing. Explain such concepts when they first come up. Mathematical framing works well.
- They make the design decisions. Present the options with their tradeoffs and a recommendation, and do not settle open choices silently.
- They question things that seem wrong, and are often right. Answer with a real argument, or concede.
- Say which numbers are measured and which are guesses. Where a quick experiment can replace a guess, run it.

**Who writes what:** Claude writes the generator. For the metrics, models, losses and training loop, the user may want to write the important parts, with Claude explaining and reviewing. Ask at the start of each of these stages.

## Keeping SPEC.md current

- When the user makes a decision, update the spec in the same turn.
- Mark your own suggestions *(proposed)*, and remove the mark only once the user agrees.
- Write it for a reader who has not seen the conversation: state what holds and why, not what was discussed or changed. Put each point where its topic is, not at the end of the section.
