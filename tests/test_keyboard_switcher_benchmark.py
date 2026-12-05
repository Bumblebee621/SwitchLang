from evaluation.compare_keyboard_switcher import error_counts, sample_words


def test_any_wrong_target_is_a_false_positive_and_not_a_correct_correction():
    assert error_counts('en', 'en', [None, 'he', 'ru', 'en']) == (2, 0)
    assert error_counts('he', 'en', [None, 'he', 'ru', 'en']) == (0, 3)


def test_sampling_preserves_frequency_and_rejects_other_scripts(tmp_path):
    path = tmp_path / 'corpus.txt'
    path.write_text('hello hello world אבד a abc123 word!\n', encoding='utf-8')
    words, eligible = sample_words(path, 'en', 10, 42)
    assert words == ['hello', 'hello', 'world']
    assert eligible == 3


def test_sampling_is_repeatable_and_covers_the_whole_file(tmp_path):
    path = tmp_path / 'corpus.txt'
    path.write_text('early\n' + 'later\n' * 100, encoding='utf-8')
    first, eligible = sample_words(path, 'en', 10, 42)
    assert first == sample_words(path, 'en', 10, 42)[0]
    assert eligible == 101
    assert len(first) == 10
    assert 'later' in first
