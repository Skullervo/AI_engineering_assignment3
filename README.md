# Assignment 3: Painter/Critic Agent with ADK

Two ADK agents which draw a picture together. 
- The Painter draws on a 200x200 canvas with tools
- The Critic looks at the image and gives feedback
- The Critic decides when the drawing is finished.

## How to run

Requires Python 3.11 or newer and the University network (or VPN).

```bash
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                   # then put your Lehmus API key in .env
python painter_critic.py
```

Output: 
- One image per round: `round_001.png`, `round_002.png`, ...
- Conversation log of agents: `conversation_log.txt`

AI model:
- Both agents utilize Gemma 4 31B on Lehmus AI through ADK's `LiteLlm` wrapper. 
- The `DeprecationWarning` printed by `LoopAgent` is expected.

## Subject prompt

> A small red house with a dark brown triangular roof, a black chimney, a brown
> door and one blue window, standing on light green grass under a light blue sky
> with a yellow sun in the sky. On the lawn, to one side of the house, stands a
> stick figure.

**Items in figure**
- Most items are simple geometric shapes. 
- The stick figure is a deliberately harder element
    - small, made of thin lines, with parts that must connect.

## Design decisions

**Workflow**
- Painter and Critic run inside `LoopAgent(sub_agents=[painter, critic], max_iterations=30)`.
- One iteration is one round: the Painter draws or refines the image, then the Critic evaluates it.
- The Critic gives qualitative feedback every round, so the drawing improves step by step. 
- ADK controls the turns. 
    - The script calls the ADK runner once, and all rounds happen inside that single call. 
    - The `async for` in `main()` reads event for logging.
- The Critic has ADK's built-in `exit_loop` tool. 
- Otherwise the loop ends at 30 rounds.

**Both agents see the canvas.**
- Before every model call, ADK runs the callback `attach_canvas` (set as `before_model_callback` on both agents). 
- It encodes the current canvas as a PNG and adds it to the request as an image part (`types.Part` with `inline_data`).
- A Painter turn consists of several model calls, one after each tool call, so the Painter sees the updated canvas after every shape it draws.

**Shape list for the Painter.** 
- Each tool call is recorded with its coordinates and color, and the Painter gets this list with the image. 
- Exact numbers let it the items precisely to image. 
- The Critic does not get the list and it judges the image only.

**Feedback.** 
- The Critic reply is stored in `output_key="feedback"` and inserted into the Painter instruction through `{feedback}` on the next round.

**Roles.** 
- The Painter instruction includes precise numbers for placement rules and drawing rules. 
- The Critic instruction holds a checklist, 
  - feedback structure (WORKS WELL / PROBLEMS / NEXT STEPS) 
  - the stopping rule

**Short context.** 
- Both agents use `include_contents="none"`, so the model does
not receive the conversation history of earlier rounds. 
- Each call gets only the instruction (with the Critic's latest feedback), the current canvas image and the tool calls of the ongoing turn. 

**Painter tools (five).** 
- Each tool draws many pixels at once and takes plain integers and a color string as input. 
- Errors are returned to the model as text.

| Tool | Used for |
|---|---|
| `fill_background` | Base color at the start (erases everything, so only on a blank canvas) |
| `draw_rectangle` | House body, door, window, chimney |
| `draw_ellipse` | Sun, head of the stick figure |
| `draw_triangle` | Roof |
| `draw_line` | Thin details: body, arms and legs of the stick figure |

**Saving images.** 
- The Painter `after_agent_callback` saves `round_NNN.png` at the end of each Painter turn. 
- The round number is kept in session state.

## Observations on the output images

The run took 5 rounds and the Critic stopped it itself with `exit_loop`.

| Round | Critic's assessment of the image |
|---|---|
| 1 | Sky, grass, sun, house body, roof and chimney correct. Window and door touch. Stick figure's limbs are crossing lines, not attached to a body |
| 2 | Window and door separate. Stick figure stands below the grass line |
| 3 | Stick figure has no recognizable head, limbs not attached to a body line |
| 4 | Everything present, but a light green block is visible behind the figure |
| 5 | All checklist items satisfied, loop ended |

**What went well**

- The large elements were correct in round 1 and were not touched again.
- The drawing improves every round, and each change follows from a specific
  line of the Critic's feedback in the log.
- The Critic's feedback was based on the image and caught small details.
- The Critic stopped on its own, well below the 30-round limit.

**What went wrong**

- The stick figure took four of the five rounds. Thin lines of a few pixels are
  hard for the model to place and to see.
- A fix created a new problem: 
    - to move the figure, the Painter covered the old one with a light green rectangle that reached into the sky, which the Critic reported in round 4. 
    - the Painter can only paint over, not erase.
- The Critic's coordinates are unreliable: 
    - in round 4 it gave y up to 650 on a 200-pixel canvas. 
    - the Painter used the coordinates from its shape list instead.
- In the last round the Critic wrote a short text and also called `exit_loop`, although instructed to write nothing else. The loop still ended correctly.
