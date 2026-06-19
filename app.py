"""Streamlit UI for the Email Generation Assistant.

Thin frontend: collects the three inputs (intent, key facts as a Word-style
bullet list, tone), runs the pipeline, and either shows the final email or runs
an interactive clarification loop. When the checker asks for clarification it
flags whether the gap is about the INTENT or the FACTS; the user's answer is
concatenated to the right place and the pipeline re-checks until it is ready.
All intelligence lives in the pipeline.
"""

from __future__ import annotations

import streamlit as st

from model_b_approach.pipeline import InputValidationError, run_pipeline
from src.bullet_input import bullet_input
from src.schemas import CheckerStatus, ClarificationTarget, TONE_OPTIONS


def _process() -> None:
    """Run the pipeline on the current working intent/facts/tone and store the
    result (or a readable error) in session state."""
    try:
        st.session_state.result = run_pipeline(
            intent=st.session_state.work_intent,
            key_facts=st.session_state.work_facts,
            tone=st.session_state.work_tone,
        )
        st.session_state.error = None
    except InputValidationError as exc:
        st.session_state.error = f"Invalid input: {exc}"
        st.session_state.result = None
    except Exception as exc:  # surface provider/config errors readably
        st.session_state.error = f"Something went wrong: {exc}"
        st.session_state.result = None


def _target_of(result) -> ClarificationTarget:
    """The clarification target, defaulting to INTENT when unspecified."""
    return result.checker_output.clarification_target or ClarificationTarget.INTENT


def main() -> None:
    st.set_page_config(page_title="Email Generation Assistant", page_icon="✉️")
    st.title("✉️ Email Generation Assistant")
    st.caption(
        "Describe what you need, list the facts, pick a tone — the assistant "
        "checks your input first, then writes a polished email."
    )

    # ------------------------------------------------------------------ inputs
    intent = st.text_area(
        "Intent — what should the email accomplish?",
        placeholder=(
            "Example: Ask my professor to disregard an accidental submission "
            "that may affect my midterm grade."
        ),
        height=80,
    )

    st.markdown(
        "**Key facts** — type a fact and press **Enter** for a new bullet, "
        "just like writing a bulleted list in a document."
    )
    key_facts = bullet_input(
        placeholder="Type a fact, then press Enter for the next bullet…",
        key="key_facts",
    )
    if key_facts:
        st.caption(f"{len(key_facts)} bullet point(s) entered.")

    tone = st.selectbox("Tone", TONE_OPTIONS, index=0)
    show_debug = st.checkbox("Show input checker details")

    # ------------------------------------------------------- start / restart
    if st.button("Generate Email", type="primary"):
        if not intent.strip():
            st.warning("Please enter an intent.")
            st.stop()
        if not key_facts:
            st.warning("Please enter at least one key fact.")
            st.stop()
        # Fresh run: seed the working copies from the current widget values.
        st.session_state.work_intent = intent.strip()
        st.session_state.work_facts = list(key_facts)
        st.session_state.work_tone = tone
        st.session_state.clar_round = 0
        st.session_state.history = []
        with st.spinner("Checking your input and writing the email..."):
            _process()

    # ----------------------------------------------------------- render state
    if st.session_state.get("error"):
        st.error(st.session_state.error)
        return

    result = st.session_state.get("result")
    if result is None:
        return

    if result.status == CheckerStatus.CLARIFY:
        _render_clarification(result)
    else:
        st.success("Here is your email:")
        st.text_area("Final email", value=result.email, height=320)

    if show_debug:
        st.subheader("Input checker output")
        st.json(result.checker_output.model_dump())


def _render_clarification(result) -> None:
    """Show the clarification question and an input box; apply the answer to the
    intent or the facts, then re-run the checker."""
    target = _target_of(result)
    label = "intent / purpose" if target == ClarificationTarget.INTENT else "facts"
    round_no = st.session_state.get("clar_round", 0) + 1

    st.warning(
        f"**Clarification needed** · _missing {label}_ · round {round_no}\n\n"
        f"{result.clarifying_question}"
    )

    # Show what the assistant is currently working with, for transparency.
    with st.expander("What the assistant has so far"):
        st.markdown(f"**Working intent:** {st.session_state.work_intent}")
        st.markdown("**Working key facts:**")
        st.markdown("\n".join(f"- {f}" for f in st.session_state.work_facts) or "_none_")

    with st.form(key=f"clar_form_{st.session_state.clar_round}", clear_on_submit=True):
        answer = st.text_area(
            "Your clarification",
            placeholder="Type your answer to the question above…",
            height=80,
        )
        submitted = st.form_submit_button("Submit clarification")

    if submitted:
        answer = answer.strip()
        if not answer:
            st.warning("Please type your clarification before submitting.")
            return

        # Concatenate the answer to the flagged part, then re-normalize/re-check.
        if target == ClarificationTarget.FACTS:
            st.session_state.work_facts = st.session_state.work_facts + [answer]
        else:
            st.session_state.work_intent = (
                st.session_state.work_intent + " " + answer
            ).strip()

        st.session_state.history.append(
            {"target": target.value, "question": result.clarifying_question, "answer": answer}
        )
        st.session_state.clar_round += 1
        with st.spinner("Re-checking with your clarification..."):
            _process()
        st.rerun()


if __name__ == "__main__":
    main()
