import os
import gradio as gr
from openai import OpenAI
from PIL import Image
import io
import base64


def encode_image_to_base64(image: Image.Image) -> str:
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def generate_study_guide(input_text: str, image: Image.Image | None, audio_file_path: str | None, course_level: str, system_prompt: str, temperature: float) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return "⚠️ Please set OPENAI_API_KEY in this Space's secrets to enable inference."

    client = OpenAI(api_key=api_key)

    # Build the content for the user message
    content_parts = []

    # If there's text input, use it as the notes
    if input_text.strip():
        content_parts.append({"type": "text", "text": f"Here are my lecture notes:\n\n{input_text}"})

    # If there's an image, encode it
    if image is not None:
        base64_image = encode_image_to_base64(image)
        content_parts.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{base64_image}", "detail": "high"}
        })

    # If there's an audio file, read text from it? For simplicity, we'll treat the audio filename as text placeholder (in a real app you'd transcribe via Whisper)
    if audio_file_path is not None and os.path.exists(audio_file_path):
        # We'll just note we received audio - real transcription would need Whisper
        content_parts.append({"type": "text", "text": f"[Audio file provided at {audio_file_path} — transcription not implemented in this demo. Please upload a text transcript instead.]"})

    if not content_parts:
        return "Please provide at least some input (text, image, or audio)."

    # Build messages
    system_msg = system_prompt if system_prompt.strip() else "You are an expert study guide creator for university students."

    user_content = content_parts if len(content_parts) > 1 else content_parts[0]["text"]

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_content}
    ]

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=temperature,
            max_tokens=2048
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"⚠️ API call failed: {e}"


# Build the Gradio interface
with gr.Blocks(title="NoteWizard™ — AI Study Guide Generator") as demo:
    gr.Markdown(
        """
        # 🧙 NoteWizard™
        **Upload a photo of your handwritten notes, a voice memo, or a PDF of slides—get back a polished study guide with key concepts, practice questions, and a summary tailored to your course level.**
        """
    )

    with gr.Row():
        with gr.Column(scale=2):
            input_text = gr.Textbox(
                label="Paste your lecture notes here (or leave blank if uploading image/audio)",
                placeholder="Paste messy text notes, slide bullet points, or a transcript...",
                lines=6
            )
            image_input = gr.Image(label="Upload a photo of handwritten notes or slides (optional)", type="pil")
            audio_input = gr.Audio(label="Upload a voice memo (optional — transcription not yet implemented, but feel free to try)", type="filepath")
            course_level = gr.Radio(
                label="Course level",
                choices=["High school", "Undergraduate (intro)", "Undergraduate (advanced)", "Graduate"],
                value="Undergraduate (intro)"
            )
            temperature = gr.Slider(minimum=0.0, maximum=1.5, step=0.1, value=0.7, label="Creativity")
            generate_btn = gr.Button("✨ Generate Study Guide", variant="primary")

        with gr.Column(scale=3):
            output = gr.Markdown(label="Your Study Guide")

    # Advanced options accordion
    with gr.Accordion("Advanced options", open=False):
        system_prompt = gr.Textbox(
            label="System prompt (optional override)",
            placeholder="e.g. You are an expert tutor...",
            lines=3
        )

    # Examples
    gr.Markdown("### 📚 Example inputs (click to load)")
    examples = gr.Examples(
        examples=[
            ["Photosynthesis: light-dependent reactions happen in thylakoid membrane. Calvin cycle in stroma. ATP and NADPH produced in light reactions used in Calvin cycle to fix CO2 into glucose. Key enzyme: RuBisCO. C4 plants have spatial separation to avoid photorespiration.", None, None, "High school", 0.7, ""],
            ["The French Revolution began in 1789 due to financial crisis, enlightenment ideas, and social inequality. Estates-General called. Third Estate forms National Assembly. Storming of Bastille July 14. Reign of Terror under Robespierre 1793-94. Napoleon coup 1799. Key document: Declaration of the Rights of Man.", None, None, "Undergraduate (intro)", 0.7, ""],
        ],
        inputs=[input_text, image_input, audio_input, course_level, temperature, system_prompt],
        outputs=output,
        fn=generate_study_guide,
        cache_examples=False
    )

    # Wire the button
    generate_btn.click(
        fn=generate_study_guide,
        inputs=[input_text, image_input, audio_input, course_level, system_prompt, temperature],
        outputs=output
    )

if __name__ == "__main__":
    demo.launch()
# tweak
# recheck this
# adjust
# fix later
# adjust
