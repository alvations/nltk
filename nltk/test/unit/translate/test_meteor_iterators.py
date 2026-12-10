import pytest

from nltk.translate.meteor_score import METEOR, meteor_score


class EmptyWordNet:
    """Keep token-reuse tests independent of downloaded synonym data."""

    def synsets(self, word):
        return []


class SinglePassTokens:
    def __init__(self, words):
        self.words = words
        self.iterations = 0

    def __iter__(self):
        self.iterations += 1
        if self.iterations > 1:
            raise AssertionError("Hypothesis tokens were iterated more than once")
        return iter(self.words)


def token_generator(words):
    yield from words


@pytest.fixture(params=["wrapper", "sentence", "corpus"])
def score(request):
    def call(references, hypothesis, **kwargs):
        if request.param == "wrapper":
            return meteor_score(
                references, hypothesis, wordnet=EmptyWordNet(), **kwargs
            )
        metric = METEOR(wordnet=EmptyWordNet(), **kwargs)
        if request.param == "sentence":
            return metric.sentence_score(references, hypothesis)
        return metric.corpus_score([references], [hypothesis])

    return call


@pytest.mark.parametrize(
    "make_tokens", [list, tuple, iter, token_generator, SinglePassTokens]
)
@pytest.mark.parametrize("best_first", [False, True])
def test_hypothesis_iterables_keep_the_best_reference(score, make_tokens, best_first):
    words = ["the", "cat"]
    references = [["red", "dog"], words]
    if best_first:
        references.reverse()
    hypothesis = make_tokens(words)
    assert score(references, hypothesis) == score(references, words) == 0.9375
    if isinstance(hypothesis, SinglePassTokens):
        assert hypothesis.iterations == 1


@pytest.mark.parametrize("make_tokens", [iter, SinglePassTokens])
def test_hypothesis_iterables_preserve_preprocessing(score, make_tokens):
    references = [["red", "dog"], ["the", "cat"]]
    words = ["prefix:the", "prefix:cat"]

    def run(hypothesis):
        calls = []

        def preprocess(word):
            calls.append(word)
            return word.removeprefix("prefix:").upper()

        return score(references, hypothesis, preprocess=preprocess), calls

    # Preprocessing still runs for every reference, on the original tokens.
    expected, expected_calls = run(words)
    actual, actual_calls = run(make_tokens(words))
    assert actual == expected == 0.9375
    assert actual_calls == expected_calls


@pytest.mark.parametrize("make_tokens", [iter, token_generator, SinglePassTokens])
def test_corpus_hypotheses_reuse_tokens_independently(make_tokens):
    references = [
        [["unrelated"], ["the", "cat", "sat", "down"]],
        [["unrelated"], ["red", "car"]],
    ]
    words = [["the", "cat", "sat", "down"], ["red", "house"]]
    metric = METEOR(wordnet=EmptyWordNet())
    expected = (1 - 0.5 * (2 / 5) ** 3) * 5 / 6
    # Five matches, two chunks, six hypothesis and six reference tokens.
    assert metric.corpus_score(references, words) == pytest.approx(expected)
    hypotheses = [make_tokens(hypothesis) for hypothesis in words]
    assert metric.corpus_score(references, hypotheses) == pytest.approx(expected)
    if make_tokens is SinglePassTokens:
        assert [hypothesis.iterations for hypothesis in hypotheses] == [1, 1]


def test_hypothesis_string_validation_is_preserved(score):
    with pytest.raises(TypeError) as error:
        score([["the", "cat"]], "the cat")
    assert str(error.value) == (
        '"hypothesis" expects pre-tokenized hypothesis (Iterable[str]): the cat'
    )


def test_reference_string_validation_is_preserved(score):
    with pytest.raises(TypeError) as error:
        score(["the cat"], iter(["the", "cat"]))
    assert str(error.value) == (
        '"reference" expects pre-tokenized reference (Iterable[str]): the cat'
    )


@pytest.mark.parametrize("make_tokens", [list, iter])
def test_empty_hypothesis_iterables_score_zero(score, make_tokens):
    assert score([["the", "cat"], ["red", "dog"]], make_tokens([])) == 0.0


def test_empty_reference_policy_is_preserved(score):
    with pytest.raises(ValueError, match="a hypothesis has no references"):
        score([], iter(["the", "cat"]))
    assert score([], iter(["the", "cat"]), on_empty="zero") == 0.0
