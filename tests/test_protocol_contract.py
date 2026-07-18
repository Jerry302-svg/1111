from pathlib import Path

from douyin_style_profiler.media import extract_aweme_data_from_share_html, select_profile_videos


FIXTURES = Path(__file__).parent / "fixtures"


def test_recorded_share_page_contract_is_still_parseable():
    html = (FIXTURES / "share_page.html").read_text(encoding="utf-8")

    item = extract_aweme_data_from_share_html(html)

    assert item is not None
    assert item["aweme_id"] == "7390000000000000001"
    assert item["video"]["play_addr"]["uri"] == "recorded-video"


def test_recorded_profile_items_keep_balanced_sampling_contract():
    items = [
        {"aweme_id": "1", "create_time": 100, "statistics": {"digg_count": 5}},
        {"aweme_id": "2", "create_time": 200, "statistics": {"digg_count": 500}},
        {"aweme_id": "3", "create_time": 300, "statistics": {"digg_count": 50}},
    ]

    selected = select_profile_videos(items, limit=3, strategy="balanced")

    assert {item["aweme_id"] for item in selected} == {"1", "2", "3"}
