import numpy as np

from idextract.ocr.paddle_backend import adapt_paddle_result


def test_adapt_paddle_v3_mapping_result() -> None:
    raw = [
        {
            "rec_texts": ["Surname", "DOE"],
            "rec_scores": [0.91, 0.95],
            "rec_polys": [
                [[10, 20], [110, 20], [110, 40], [10, 40]],
                [[130, 20], [190, 20], [190, 40], [130, 40]],
            ],
        }
    ]

    tokens = adapt_paddle_result(raw, image_shape=(100, 200, 3))

    assert [token.text for token in tokens] == ["Surname", "DOE"]
    assert tokens[0].bounding_box.x1 == 0.05
    assert tokens[0].bounding_box.y1 == 0.2
    assert tokens[1].confidence == 0.95


def test_adapt_legacy_paddle_result() -> None:
    raw = [
        [
            [
                [[10, 20], [110, 20], [110, 40], [10, 40]],
                ("DOB", 0.88),
            ]
        ]
    ]

    tokens = adapt_paddle_result(raw, image_shape=(100, 200, 3))

    assert len(tokens) == 1
    assert tokens[0].text == "DOB"
    assert tokens[0].normalized_text == "DOB"


def test_adapt_box_points() -> None:
    tokens = adapt_paddle_result(
        [{"rec_texts": ["ID"], "rec_scores": [0.8], "rec_boxes": np.asarray([[5, 10, 25, 20]])}],
        image_shape=(100, 50, 3),
    )

    assert tokens[0].bounding_box.x1 == 0.1
    assert tokens[0].bounding_box.x2 == 0.5
