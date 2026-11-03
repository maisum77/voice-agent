"""The voice agent as one pipecat pipeline definition (phase 5).

Plan B.3 sketches exactly this; the 1.13 API differs from the sketch in
three deliberate ways, each recorded where it bites:

- VAD now belongs to the user context aggregator (``LLMUserAggregatorParams
  .vad_analyzer``), not to the transport params;
- the user aggregator sits AFTER the STT (it consumes the finalised
  transcription into the context piecemeal per turn) while its VAD events
  travel upstream so the segmented STT can flush its buffer;
- the assistant aggregator closes the pipeline after the output, per the
  pipecat plumbing docs, so the history keeps what was actually spoken.

Keep/fix decisions moved across unchanged: the serious-mode guard is
enforced per turn before the reply streams (on_user_turn_message_added),
tag hygiene rides with the text frames, and the voice is the phase-4
NeuTTS Air path (bank refs pre-encoded, chunked utterance passes).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import (  # noqa: E402
    LocalSmartTurnAnalyzerV3,
)
from pipecat.audio.vad.silero import SileroVADAnalyzer  # noqa: E402
from pipecat.audio.vad.vad_analyzer import VADParams  # noqa: E402
from pipecat.pipeline.pipeline import Pipeline  # noqa: E402
from pipecat.processors.aggregators.llm_context import LLMContext  # noqa: E402
from pipecat.processors.aggregators.llm_response_universal import (  # noqa: E402
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
    LLMUserAggregator,
)
from pipecat.services.openai.llm import OpenAILLMService  # noqa: E402
from pipecat.transports.base_transport import TransportParams  # noqa: E402
from pipecat.turns.user_stop.turn_analyzer_user_turn_stop_strategy import (  # noqa: E402
    TurnAnalyzerUserTurnStopStrategy,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies  # noqa: E402

from pipeline.rt.echo_gate import SelfEchoGate  # noqa: E402
from pipeline.rt.emotion_guard import EmotionGuardProcessor  # noqa: E402
from pipeline.rt.moonshine_stt import MoonshineSTT  # noqa: E402
from pipeline.rt.neutts_service import NeuttsAirService  # noqa: E402

DEFAULT_SYSTEM_PROMPT = (
    "You are a warm, dryly funny British voice assistant in your early "
    "thirties, talking to a colleague sitting next to you. Speak naturally "
    "and conversationally in plain spoken English. "
    "LENGTH: answer first - the first sentence must stand alone as the "
    "whole answer, because the user can cut in at any point and only the "
    "first sentence is guaranteed to be heard. Everything after the first "
    "sentence is optional elaboration, not preamble. Default length is "
    "50-100 spoken words (a few sentences); use 10-25 words for commands "
    "and yes/no, and 150-250 words only when the user asks to explain, "
    "walk through, or go deeper. The runtime enforces these caps. "
    "STYLE: start each reply with a delivery tag like [emotion:neutral], "
    "[emotion:amused], [emotion:warm], [emotion:focused] or "
    "[emotion:serious], chosen from what the user's message feels like. "
    "Never yammer, never speak markdown, file paths, code, stack traces or "
    "raw tool output - turn tool results into at most two spoken sentences "
    "plus \"the rest is on screen\". In a data-loss or security panic the "
    "delivery is serious and there is no laughing."
)


def build_pipeline(
    *,
    transport: Optional["object"] = None,  # noqa: F821  (BaseTransport)
    head=None,
    tail=None,
    brain_base_url: str = "http://127.0.0.1:8080/v1",
    brain_model: str = "qwen35-08b-emotion",
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    bank_dir: Path | None = None,
    tts=None,
    stt=None,
    llm=None,
    echo_gate: bool = True,
    echo_margin: float = 2.4,
):
    """Assemble the agent's pipeline.

    Returns (pipeline, context, user_agg, guard, bot_agg).

    ``head``/``tail`` stand in for ``transport.input()/output()`` on the
    bench (synthetic mic / output tap); a real transport leaves them None.
    Any of ``tts``/``stt``/``llm`` may be pre-built by the caller (the
    bench warms the voice engine before the pipeline starts).
    """
    head = head if head is not None else transport.input()
    tts = tts if tts is not None else NeuttsAirService(bank_dir=bank_dir)
    stt = stt if stt is not None else MoonshineSTT()
    if llm is None:
        # The sampling contract lives here: llama.cpp has no server-side
        # --stop in the pinned build, and the plan's double-newline stop
        # (HF-10) must survive whichever brain serves the socket
        # (llama-server on the target, mlx_lm on the dev box). The service
        # default is 160 tokens (plan level L2); the per-turn budget is
        # passed on every generate call from pipeline/rt/dialog.py, so this
        # default only matters for tiers that do not override it.
        llm = OpenAILLMService(
            api_key="local",
            base_url=brain_base_url,
            model=brain_model,
            settings=OpenAILLMService.Settings(
                temperature=0.7,
                top_p=0.9,
                max_tokens=260,
            ),
        )
    guard = EmotionGuardProcessor()

    # Self-echo gate: without it the mic hears the bot through the speakers,
    # VAD starts a "user turn" mid-reply and pipecat cancels the reply - the
    # bot speaks one word and stops. The gate zeroes the mic audio while the
    # bot speaks, unless a voice louder than the bot's own echo shows up,
    # which is exactly a barge-in.
    gate = SelfEchoGate(enabled=bool(echo_gate), margin=float(echo_margin))

    context = LLMContext(messages=[{"role": "system", "content": system_prompt}])
    user_agg, bot_agg = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            # The plan contract is table 2: pdp VAD with the short stop
            # window hands utterances to Smart Turn; the model, not the
            # silence, decides; incomplete utterances are held.
            user_turn_strategies=UserTurnStrategies(
                stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=LocalSmartTurnAnalyzerV3())]
            ),
            vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.5)),
            # pipecat's default empty-turn recovery injects a `developer`
            # message mid-conversation, which this GGUF's chat template
            # rejects ("System message must be at the beginning"). Barging
            # in already cancels the reply; no recovery prompt is needed.
            empty_user_turn=None,
        ),
    )

    # Serious-turn enforcement: the guard flips on the user's own words
    # before the brain streams the reply that must obey them.
    async def _on_user_message(aggregator, message):
        guard.note_user_turn(guard.state, message.content)

    user_agg.add_event_handler("on_user_turn_message_added", _on_user_message)

    items = [head, gate, stt, user_agg, llm, guard, tts]
    if transport is not None:
        items.append(transport.output())
    else:
        items.append(tail)
    items.append(bot_agg)
    return Pipeline(items), context, user_agg, guard, bot_agg
