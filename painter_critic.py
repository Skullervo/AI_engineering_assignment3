# painter_critic.py - Assignment 3: Painter/Critic Agent with ADK

# --- Imports ---
import asyncio
import io
import os

from dotenv import load_dotenv
from PIL import Image, ImageDraw

from google.adk.agents import LlmAgent, LoopAgent
from google.adk.agents.run_config import RunConfig
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.adk.tools import exit_loop
from google.genai import types


# --- Model ---
load_dotenv() # load env variables

model = LiteLlm(
    model=os.environ.get("LEHMUS_MODEL", "openai/jwwqblcgkizlhxjjbkcp"),
    api_base=os.environ.get("LEHMUS_API_BASE", "https://api.lehmus-ai.oulu.fi/v1"),
    api_key=os.environ["LEHMUS_API_KEY"],
)

# --- Subject and settings ---
SUBJECT = (
    "A small red house with a dark brown triangular roof, a black chimney, a brown door and one "
    "blue window, standing on light green grass under a light blue sky with a yellow "
    "sun in the sky. On the lawn, to one side of the house, stands a stick figure."
)

# --- Max iteration rounds for agents ---
MAX_ROUNDS = 30


# --- Canvas ---
canvas = Image.new("RGB", (200, 200), "white")

# --- List of shapes drawn so far (incl. coordinates) ---
shapes = [] # painter gets this list in addition to the image


# --- Painter tools (5 different) ---

# Each tool draws many pixels at once, not a single pixel.

def _draw(shape: str, xy: list, **kwargs) -> str:
    """Helper: draws a shape and returns a short confirmation to the model.
    An error (e.g. unknown color) is returned as text so the model can correct it."""
    try:
        getattr(ImageDraw.Draw(canvas), shape)(xy, **kwargs)
        shapes.append(f"{shape} {xy} color={kwargs.get('fill')}")
        return f"ok: {shape} {xy}"
    except Exception as e:
        return f"error: {e}"


def fill_background(color: str) -> str:
    """Fill the whole 200x200 canvas with one color. Erases everything.
    Use only on a blank white canvas at the very start, never later.

    Args:
        color: Color name ("skyblue") or hex code ("#87ceeb").
    """
    shapes.clear()
    return _draw("rectangle", [0, 0, 199, 199], fill=color)


def draw_rectangle(x1: int, y1: int, x2: int, y2: int, color: str) -> str:
    """Draw a filled rectangle. (0,0) is top-left, (199,199) is bottom-right.

    Args:
        x1: Left edge.
        y1: Top edge.
        x2: Right edge (must be >= x1).
        y2: Bottom edge (must be >= y1).
        color: Color name or hex code.
    """
    return _draw("rectangle", [x1, y1, x2, y2], fill=color)


def draw_ellipse(x1: int, y1: int, x2: int, y2: int, color: str) -> str:
    """Draw a filled ellipse (or circle) inside the given bounding box.

    Args:
        x1: Left edge of the bounding box.
        y1: Top edge of the bounding box.
        x2: Right edge (must be >= x1).
        y2: Bottom edge (must be >= y1).
        color: Color name or hex code.
    """
    return _draw("ellipse", [x1, y1, x2, y2], fill=color)


def draw_line(x1: int, y1: int, x2: int, y2: int, color: str, width: int) -> str:
    """Draw a straight line from (x1, y1) to (x2, y2).

    Args:
        x1: Start x.
        y1: Start y.
        x2: End x.
        y2: End y.
        color: Color name or hex code.
        width: Line thickness in pixels (1-20).
    """
    return _draw("line", [x1, y1, x2, y2], fill=color, width=width)


def draw_triangle(x1: int, y1: int, x2: int, y2: int, x3: int, y3: int, color: str) -> str:
    """Draw a filled triangle with corners (x1, y1), (x2, y2) and (x3, y3).
    Use this for roofs and other pointed shapes instead of thick lines.

    Args:
        x1: First corner x.
        y1: First corner y.
        x2: Second corner x.
        y2: Second corner y.
        x3: Third corner x.
        y3: Third corner y.
        color: Color name or hex code.
    """
    return _draw("polygon", [(x1, y1), (x2, y2), (x3, y3)], fill=color)


# --- Callbacks: canvas image for the agents, saving each round ---
def attach_canvas(callback_context, llm_request):
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    llm_request.contents.append(types.Content(role="user", parts=[
        types.Part(text="Current canvas (200x200 pixels):"),
        types.Part(inline_data=types.Blob(mime_type="image/png", data=buf.getvalue())),
    ]))
    if callback_context.agent_name == "Painter" and shapes:
        llm_request.contents.append(types.Content(role="user", parts=[
            types.Part(text="Shapes drawn so far, oldest first (later shapes cover "
                            "earlier ones). Coordinates are [x1, y1, x2, y2]:\n"
                            + "\n".join(shapes)),
        ]))
    return None


def save_round_image(callback_context):
    n = callback_context.state.get("round", 0) + 1
    callback_context.state["round"] = n
    canvas.save(f"round_{n:03d}.png")
    return None


# --- Agent 1: Painter ---
painter = LlmAgent(
    name="Painter",
    model=model,
    instruction=f"""
                    You are the Painter: 
                        - You draw on a 200x200 pixel digital canvas by calling your drawing tools. 
                    
                    Coordinates: 
                        - (0,0) is top-left, (199,199) is bottom-right.

                    Subject to draw: 
                        - {SUBJECT}

                    Feedback from the Critic on the previous round: 
                        - {{feedback}}

                    How to work:
                        1. Before each step, you will be shown an image of the current content of the drawing area. Examine it first.
                        2. You will also receive a list of the shapes drawn so far and their exact coordinates. Use these figures to place new shapes accurately.
                        3. Make a maximum of 8 function calls per round.
                        4. Keep everything that the evaluator noted as working well, and only change the items mentioned under PROBLEMS.
                        5. Once you are finished with this round, stop making function calls and provide a one- or two-sentence description of the changes you have made.
                    Placement rules:
                        1. The door and the window must be located entirely within the rectangle formed by the house frame.
                        2. The door and the window must not overlap.
                        3. The y-coordinate of the bottom edge of the door must match the y-coordinate of the bottom edge of the house frame.
                        4. The bottom edge of the triangle forming the roof must be level with the top edge of the house frame, and it must be wider than the top edge of the rectangle formed by the house frame.
                        5. The bottom edge of the house must be level with the top edge of the grass.
                    Drawing rules:
                        1. If the drawing area is completely white, start by using the `fill_background` function.
                        2. Draw large shapes first, and small details last (shapes drawn later will cover those drawn earlier).
                        3. If there is already a drawing on the canvas, DO NOT use the `fill_background` function.
                        4. Do not stack multiple shapes on top of each other to fix a single element.
                        5. Use the `draw_triangle` function for roofs. 
                        6. Use the `draw_line` function only for thin details.
                        7. Draw the stick figure last, once you have finished the other items.
                        8. The incorrectly drawn parts of the items are removed before correction.
                        9. To correct an incorrect shape, first cover it with the color that should be behind it (for example, the color of the sky), and then redraw the corrected shape.
                """,
    tools=[fill_background, draw_rectangle, draw_ellipse, draw_line, draw_triangle],
    before_model_callback=attach_canvas,
    after_agent_callback=save_round_image,
    include_contents="none",
)


# --- Agent 2: Critic ---
critic = LlmAgent(
    name="Critic",
    model=model,
    instruction=f"""
                    You are the Critic: 
                        - You evaluate a drawing made by the Painter.
                        - You are shown the actual canvas image. Judge ONLY what you can see in the image,
                          not what the Painter says it drew.

                    The intended subject: 
                        - {SUBJECT}

                    Information related to the Painter:
                        - The Painter can only draw filled rectangles, ellipses, triangles and straight
                          lines on a 200x200 canvas ((0,0) is top-left), so expect a simple, flat style
                          drawing. 
                        - Do not ask for perfection, realism, shading or texture.

                    Checklist: 
                        1. Sky, grass, house body, roof, door, window, sun.
                        2. If every item on the checklist is visible, recognizable, and roughly in the right
                        place and color, the drawing is FINISHED. 
                        3. The window and the door must be separate from each other. Their edges must not touch each other.
                        4. Stick figure should stand on grass at left side of house and 
                           be drawn with black color and have two legs and two hands
                        5. On the stick figure's body, the arms are attached slightly below the head and extend upwards and outwards. 
                           The legs are attached to the lower part of the body and extend downwards and outwards.
                        6. Check that the stick figure has exactly two arms and two legs starting from body. Remove any extra limbs.
                        7. Call the exit_loop tool when drawing is finished and write
                           nothing else. 
                        8. Small flaws in size or alignment are acceptable.

                    Otherwise reply with feedback in exactly this structure:
                        - WORKS WELL: what is already good (keep it).
                        - PROBLEMS: only checklist items that are missing, unrecognizable, or clearly in
                          the wrong place or color. Never ask for anything that is not in the subject.
                        - If a color is wrong, name an exact replacement as a hex code.
                        - NEXT STEPS: 1-3 concrete instructions with approximate pixel coordinates and
                          colors".
                """,
    tools=[exit_loop],
    before_model_callback=attach_canvas,
    output_key="feedback",
    include_contents="none",
)


# --- Loop: Painter + Critic, max 30 rounds ---
root_agent = LoopAgent(
    name="PainterCriticLoop",
    sub_agents=[painter, critic],
    max_iterations=MAX_ROUNDS,
)


# --- Run and log ---
async def main():
    runner = InMemoryRunner(agent=root_agent, app_name="painter_critic")
    session = await runner.session_service.create_session(
        app_name="painter_critic",
        user_id="student",
        state={"feedback": "No feedback yet. This is the first round.", "round": 0},
    )
    start = types.Content(role="user", parts=[types.Part(text=f"Draw this: {SUBJECT}")])

    with open("conversation_log.txt", "w", encoding="utf-8") as log:
        def out(line):
            print(line)
            log.write(line + "\n")

        out(f"SUBJECT: {SUBJECT}\n")

        async for event in runner.run_async(
            user_id="student",
            session_id=session.id,
            new_message=start,
            run_config=RunConfig(max_llm_calls=2000),
        ):
            if not event.content or not event.content.parts:
                continue
            for part in event.content.parts:
                if part.text:
                    out(f"[{event.author}] {part.text.strip()}\n")
                if part.function_call:
                    out(f"[{event.author}] TOOL {part.function_call.name}"
                        f"({dict(part.function_call.args or {})})")
                if part.function_response:
                    out(f"    -> {part.function_response.response}")

        final = await runner.session_service.get_session(
            app_name="painter_critic", user_id="student", session_id=session.id)
        out(f"Finished after {final.state['round']} round(s).")


if __name__ == "__main__":
    asyncio.run(main())