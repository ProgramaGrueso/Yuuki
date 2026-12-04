"""Pruebas unitarias para `StyleIntentDetector` en español (< 1 ms)."""

from __future__ import annotations

import time

import pytest

from milixita.server.ws_protocol import VocalStyleId
from milixita.tts.intent_detector import StyleIntentDetector


@pytest.mark.parametrize(
    ("utterance", "expected_style"),
    [
        ("habla en tono normal y natural por favor", VocalStyleId.NORMAL),
        ("háblame en tono cálido y cercana", VocalStyleId.CALIDA_CERCANA),
        ("háblame más sensualmente", VocalStyleId.SENSUAL),
        ("susúrrame", VocalStyleId.SUSURRO),
        ("ponte más seria", VocalStyleId.SERIA),
        ("responde en tono profesional y formal", VocalStyleId.PROFESIONAL),
        ("háblame más alegre y con energía", VocalStyleId.ALEGRE),
        ("dímelo más tranquila y con calma", VocalStyleId.TRANQUILA),
        ("háblame con voz empática y preocupada", VocalStyleId.PREOCUPACION),
        ("explícamelo de forma didáctica paso a paso", VocalStyleId.EXPLICATIVA_DIDACTICA),
    ],
)
def test_detects_all_10_styles(utterance: str, expected_style: VocalStyleId) -> None:
    detector = StyleIntentDetector()
    res = detector.detect(utterance)
    assert res.matched is True
    assert res.target_style is expected_style
    assert res.confidence >= 0.85
    assert res.is_reversion is False


def test_reversion_and_negation() -> None:
    detector = StyleIntentDetector()

    # Reversión a estilo previo distinto cuando el actual es el negado
    res1 = detector.detect(
        "no seas tan seria",
        current_style=VocalStyleId.SERIA,
        previous_style=VocalStyleId.CALIDA_CERCANA,
    )
    assert res1.matched is True
    assert res1.is_reversion is True
    assert res1.target_style is VocalStyleId.CALIDA_CERCANA
    assert res1.confidence >= 0.85

    # Reversión por defecto a normal
    res2 = detector.detect(
        "deja de susurrar por favor",
        current_style=VocalStyleId.SUSURRO,
        previous_style=VocalStyleId.NORMAL,
    )
    assert res2.matched is True
    assert res2.is_reversion is True
    assert res2.target_style is VocalStyleId.NORMAL

    res3 = detector.detect(
        "no me hables así",
        current_style=VocalStyleId.SENSUAL,
        previous_style=VocalStyleId.TRANQUILA,
    )
    assert res3.matched is True
    assert res3.is_reversion is True
    assert res3.target_style is VocalStyleId.TRANQUILA

    res4 = detector.detect("vuelve a hablar normal por favor", current_style=VocalStyleId.SERIA)
    assert res4.matched is True
    assert res4.is_reversion is True
    assert res4.target_style is VocalStyleId.NORMAL

    res5 = detector.detect("vuelve a hablar alegre por favor", current_style=VocalStyleId.SERIA)
    assert res5.matched is True
    assert res5.is_reversion is False
    assert res5.target_style is VocalStyleId.ALEGRE


@pytest.mark.parametrize(
    "utterance",
    [
        "esa película estuvo muy seria",
        "esa película estuvo más seria que la anterior",
        "la reunión de ayer estuvo muy profesional",
        "hoy amanecí preocupada por el tráfico",
        "ese libro es muy didáctico para aprender",
        "mi perro está muy alegre esta mañana",
        "la noche estuvo tranquila en el barrio",
    ],
)
def test_rejects_third_person_false_positives(utterance: str) -> None:
    detector = StyleIntentDetector()
    res = detector.detect(utterance)
    assert res.matched is False
    assert res.target_style is None


def test_detector_latency_under_1ms() -> None:
    detector = StyleIntentDetector()
    samples = [
        "háblame más sensualmente",
        "susúrrame",
        "ponte más seria",
        "no seas tan seria",
        "esa película estuvo muy seria",
        "explícamelo paso a paso como profe",
    ]
    # Warmup
    for s in samples:
        detector.detect(s)

    t0 = time.perf_counter()
    iterations = 200
    for i in range(iterations):
        res = detector.detect(samples[i % len(samples)])
        assert res.latency_ms < 1.0
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    mean_ms = elapsed_ms / iterations
    assert mean_ms < 1.0
