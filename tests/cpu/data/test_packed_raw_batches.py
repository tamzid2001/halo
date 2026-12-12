"""Packing consumes the same ordered IDs as the row tokenizer after rejection."""

import pytest
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import coordinated_pack, scratch_dataset_maps
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import _tokenize_splits
from halo.data.preprocessed.tokenization import tokenize_dataset


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
@pytest.mark.parametrize("append", [True, False])
def test_packed_raw_parity(tmp_path, strategy, append):
    backend = Tokenizer(WordLevel({"?": 0, "<e>": 1, "hello": 2, "東京": 3}, unk_token="?"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<e>", unk_token="?")
    config = PreprocessingConfig(
        model_name_or_path="local",
        mode="text",
        pack_sequences=True,
        max_length=16,
        train_on_completions_only=False,
        packing_strategy=strategy,
        append_eos=append,
        tokenizer_backend="hf",
        num_proc=1,
    )
    texts = [None, ""] * 75 + ["hello 東京", " ", "hello " * 43, "東京", "<e>", "🥬"] * 180
    ds = Dataset.from_dict({"text": texts, "labels": [99] * len(texts)})
    with scratch_dataset_maps(str(tmp_path / "maps")):
        ref = coordinated_pack(tokenize_dataset(ds, tokenizer, config), 16, strategy=strategy, num_proc=1)
        candidate = _tokenize_splits({"train": ds}, tokenizer, config, None)["train"]
        assert candidate.features == ref.features
        assert candidate.to_dict() == ref.to_dict()
        with pytest.raises(ValueError, match="Every example"):
            _tokenize_splits({"train": ds.select(range(140))}, tokenizer, config, None)
        with pytest.raises(ValueError, match="Every example"):
            _tokenize_splits({"train": ds.remove_columns("text")}, tokenizer, config, None)
