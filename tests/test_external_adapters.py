import json

import pytest

from cosar.eval.external import REGISTRY, get_adapter


def wj(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def test_registry_complete():
    assert len(REGISTRY) == 10
    assert get_adapter("dailyomni").name == "dailyomni"
    with pytest.raises(KeyError):
        get_adapter("nope")


def test_dailyomni(tmp_path):
    touch(tmp_path / "Videos/abc/abc_video.mp4")
    touch(tmp_path / "Videos/abc/abc_audio.wav")
    wj(tmp_path / "qa.json", [
        {"Question": "Which came first?", "Choice": ["A. dog", "B. cat", "C. bird", "D. fish"], "Answer": "B",
         "video_id": "abc", "Type": "Event Sequence", "video_duration": "30s"},
        {"Question": "Why?", "Choice": ["A. x", "B. y", "C. z", "D. w"], "Answer": "D", "video_id": "abd",
         "Type": "Inference", "video_duration": "60s"}])
    items = list(get_adapter("dailyomni").items(tmp_path))
    assert len(items) == 2 and items[0].options == ["dog", "cat", "bird", "fish"] and items[0].answer == "B"
    assert items[0].video.endswith("abc_video.mp4") and items[0].audio.endswith("abc_audio.wav")
    assert items[1].video is None and items[0].tau_q is None
    a = get_adapter("dailyomni")
    assert a.score(items[0], "The answer is B.") == 1.0 and a.score(items[0], "C") == 0.0
    agg = a.aggregate([{"task": i.task, "score": s} for i, s in zip(items, (1.0, 0.0))])
    assert agg["overall"] == 0.5 and agg["task/Inference"] == 0.0


def test_videomme(tmp_path):
    touch(tmp_path / "data/YT1.mp4")
    wj(tmp_path / "annotations.json", [
        {"video_id": "001", "duration": "short", "domain": "Knowledge", "sub_category": "Bio", "videoID": "YT1",
         "question_id": "001-1", "task_type": "Counting Problem", "question": "How many?",
         "options": ["A. 1", "B. 2", "C. 3", "D. 4"], "answer": "C"},
        {"video_id": "002", "duration": "long", "domain": "Sports", "sub_category": "Ball", "videoID": "YT2",
         "question_id": "002-1", "task_type": "Temporal Perception", "question": "When?",
         "options": ["A. a", "B. b", "C. c", "D. d"], "answer": "A"}])
    a = get_adapter("videomme")
    items = list(a.items(tmp_path))
    assert len(items) == 1 and items[0].task == "short/Counting Problem" and items[0].meta["duration"] == "short"
    assert items[0].video.endswith("YT1.mp4") and items[0].options[2] == "3"
    allq = list(get_adapter("videomme", durations=None).items(tmp_path))
    assert len(allq) == 2 and a.score(items[0], "C") == 1.0 and a.score(allq[1], "B") == 0.0
    agg = a.aggregate([{"task": allq[0].task, "score": 1.0}, {"task": allq[1].task, "score": 0.0}])
    assert agg["duration/short"] == 1.0 and agg["duration/long"] == 0.0

def test_worldsense(tmp_path):
    touch(tmp_path / "videos/v1.mp4")
    wj(tmp_path / "worldsense_qa.json", {
        "v1": {"video_id": "v1", "video_duration": "60s", "duration": "<1min", "domain": "Music",
               "task0": {"task_domain": "Recognition", "task_type": "Attribute Recognition", "question": "Q?",
                         "candidates": ["A. a", "B. b", "C. c", "D. d"], "answer": "B"},
               "task1": {"task_domain": "Reasoning", "task_type": "Counting", "question": "Q2?",
                         "candidates": ["A. a", "B. b", "C. c"], "answer": "A"}},
        "v2": {"video_id": "v2", "domain": "Games",
               "task0": {"task_domain": "Understanding", "task_type": "Spatial Relation", "question": "Q3?",
                         "candidates": ["A. a", "B. b", "C. c", "D. d"], "answer": "D"}}})
    a = get_adapter("worldsense")
    items = list(a.items(tmp_path))
    assert [i.item_id for i in items] == ["v1_task0", "v1_task1", "v2_task0"]
    assert items[0].video.endswith("v1.mp4") and items[2].video is None and items[1].options == ["a", "b", "c"]
    assert items[0].answer == "B" and items[0].meta["domain"] == "Music" and items[0].task == "Attribute Recognition"
    assert a.score(items[0], "B") == 1.0 and a.score(items[2], "A") == 0.0

def test_streamingbench_omni(tmp_path):
    touch(tmp_path / "videos/sample_7_Emotion_Recognition.mp4")
    touch(tmp_path / "videos/sample_30_Scene_Understanding_26-50.mp4")
    touch(tmp_path / "videos/sample_17_Emotion_Recognition.mp4")
    (tmp_path / "Omni_Source_Understanding.csv").write_text(
        "question_id,task_type,question,time_stamp,answer,options,temporal_clue_type,frames_required\n"
        "Emotion Recognition_sample_7_1,Emotion Recognition,Mood?,00:01:30,B,\"['A. happy', 'B. sad', 'C. angry', 'D. calm']\",Prior,1\n"
        "Real Time Visual Understanding_sample_8_1,Object Perception,What?,00:00:10,A,\"['A. x', 'B. y']\",Prior,1\n"
        "Scene Understanding_sample_30_2,Scene Understanding,Where?,00:00:45,C,\"['A.room', 'B.street', 'C.park', 'D.car']\",Concurrent,1\n")
    a = get_adapter("streamingbench_omni")
    items = list(a.items(tmp_path))
    assert len(items) == 2 and items[0].tau_q is None and items[0].clip == (0.0, 90.0)
    assert items[0].video.endswith("sample_7_Emotion_Recognition.mp4") and items[0].options[1] == "sad"
    assert items[1].video.endswith("sample_30_Scene_Understanding_26-50.mp4") and items[1].options[0] == "room"
    assert a.score(items[0], "B") == 1.0 and a.score(items[0], "A") == 0.0

def test_phostream(tmp_path):
    touch(tmp_path / "videos/rec/clip1.mp4")
    wj(tmp_path / "dataset/phostream_annotations.json", [
        {"video_path": "rec/clip1.mp4", "verified_responses": [
            {"user_query": "What app is shown?", "timestamp_question": "04:40", "time_type": "instant",
             "response": "a train app", "capability": "UI & Digital Interface Navigation"},
            {"user_query": "Tell me when she explains her plan.", "timestamp_question": "0:36",
             "timestamp_proactive": "00:42", "time_type": "forward", "response": "she goes early",
             "capability": "Audio-Visual Association"}]},
        {"video_path": "rec/clip2.mp4", "verified_responses": []}])
    a = get_adapter("phostream")
    items = list(a.items(tmp_path))
    assert len(items) == 2 and a.streaming and a.open_ended and items[0].options == []
    assert items[0].tau_q == 280.0 and items[0].tau_ev == 280.0 and items[1].tau_q == 36.0 and items[1].tau_ev == 42.0
    assert items[0].video.endswith("clip1.mp4") and items[1].task == "forward"
    from cosar.eval.external.phostream import timing_category
    rows = [dict(task="instant", tau_q=280.0, tau_ev=280.0, tau=280.5, judge_score=4),
            dict(task="instant", tau_q=280.0, tau_ev=280.0, tau=281.0, judge_score=5),
            dict(task="forward", tau_q=36.0, tau_ev=42.0, tau=37.0, judge_score=5),
            dict(task="forward", tau_q=36.0, tau_ev=42.0, tau=43.5, judge_score=3)]
    assert [timing_category(r) for r in rows] == ["valid", "late", "early", "valid"]
    agg = a.aggregate(rows)
    assert agg["PhoStream"] == (80 + 0 + 0 + 60) / 4 and agg["early/forward"] == 0.5

def test_avtrace(tmp_path):
    touch(tmp_path / "videos/s1.mp4")
    (tmp_path / "test.jsonl").write_text("\n".join(json.dumps(r) for r in [
        {"id": "t1", "video": "videos/s1.mp4", "task": "sync", "question": "Is the audio in sync?", "answer": "yes"},
        {"id": "t2", "video": "videos/s2.mp4", "task": "next_step", "question": "What next?",
         "options": ["A. open", "B. close"], "answer": "B", "clip_start": 1.0, "clip_end": 4.0}]))
    a = get_adapter("avtrace")
    items = list(a.items(tmp_path, "test"))
    assert items[0].video.endswith("s1.mp4") and items[1].clip == (1.0, 4.0) and items[1].answer == "B"
    assert a.score(items[0], "Yes, it is.") == 1.0 and a.score(items[0], "No") == 0.0
    assert a.score(items[1], "B") == 1.0


def test_dave(tmp_path):
    touch(tmp_path / "epic_files/P01_01+05-41+05-58+crow_0.mp4")
    touch(tmp_path / "ego4d_files/u1+car_horn_0.mp4")
    (tmp_path / "exclude_videos.txt").write_text("P01_01 train 3600\n")
    av = {"choices": ["take celery", "put down board", "throw things", "pour celery", "none of the above"],
          "ground_truth": 3}
    wj(tmp_path / "epic.json", [
        {"video_id": "P01_01", "audio_class": "crow", "type": "regular",
         "video_with_overlayed_audio_path": "epic_files/P01_01+05-41+05-58+crow_0.mp4",
         "choice_metadata": {"audio_visual_alignment": av}},
        {"video_id": "P30_05", "audio_class": "crow", "type": "none_of_the_above_no_sound",
         "video_with_overlayed_audio_path": "epic_files/P30_05+00-01+00-20+crow_0.mp4",
         "choice_metadata": {"audio_visual_alignment": dict(av, ground_truth=4)}}])
    wj(tmp_path / "ego4d.json", [
        {"video_id": "u1", "audio_class": "car_horn", "type": "regular",
         "video_with_overlayed_audio_path": "ego4d_files/u1+car_horn_0.mp4",
         "choice_metadata": {"audio_visual_alignment": dict(av, ground_truth=0)}}])
    a = get_adapter("dave")
    items = list(a.items(tmp_path))
    assert [i.answer for i in items] == ["D", "E", "A"] and items[0].video.endswith("crow_0.mp4") and items[1].video is None
    assert "car horn sound" in items[2].question and items[0].meta["seen_video"] and not items[1].meta["seen_video"]
    rows = [dict(task=i.task, meta=i.meta, score=s) for i, s in zip(items, (1.0, 0.0, 1.0))]
    agg = a.aggregate(rows)
    assert agg["DAVE"] == 2 / 3 and agg["DAVE_Sync"] == 1.0 and agg["DAVE_clean"] == 0.5 and agg["DAVE_Sync_clean"] == 1.0
    assert agg["n_clean"] == 2

def test_mmabench(tmp_path):
    touch(tmp_path / "sources/V1_30.mp4")
    touch(tmp_path / "sources/A1_0.mp4")
    cls = "Accordion, Bird, Cat, Dog, Frog, Vehicle, Brass_instrument"
    pv = f"Which class best describes the visual content of this video? Options: {cls}. Answer using a single class name."
    pa = pv.replace("visual content", "audio content")
    vs, au = {"ytid": "V1", "start": 30.0, "end": 40.0}, {"ytid": "A1", "start": 0.0, "end": 7.0}
    rows = [dict(id=1, prompt=pv, answer="Accordion", question_type="visual", misalignment_type="baseline",
                 visual_source=vs, audio_source=vs),
            dict(id=2, prompt=pa, answer="Accordion", question_type="audio", misalignment_type="baseline",
                 visual_source=vs, audio_source=vs),
            dict(id=3, prompt="Does the audio and video align?", answer="yes", question_type="match",
                 misalignment_type="baseline", visual_source=vs, audio_source=vs),
            dict(id=4, prompt=pv, answer="Accordion", question_type="visual", misalignment_type="replace_diff",
                 visual_source=vs, audio_source=au),
            dict(id=5, prompt=pa, answer="Frog", question_type="audio", misalignment_type="replace_diff",
                 visual_source=vs, audio_source=au)]
    (tmp_path / "mma_bench_va_alignment.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    a = get_adapter("mmabench")
    items = list(a.items(tmp_path))
    assert [i.task for i in items] == ["visual/aligned", "audio/aligned", "visual/misaligned", "audio/misaligned"]
    assert all(len(i.options) == 4 and len(set(i.options)) == 4 for i in items)
    assert items[0].audio is None and items[3].audio.endswith("A1_0.mp4") and items[3].video.endswith("V1_30.mp4")
    assert items[3].options[ord(items[3].answer) - 65] == "Frog" and "Accordion" in items[3].options
    assert items[3].meta["conflict_letter"] == "ABCD"[items[3].options.index("Accordion")]
    assert items[0].question.startswith("Which class") and "Options" not in items[0].question
    rows = [dict(task=i.task, meta=i.meta, score=s, answer_pred=i.meta["conflict_letter"] or i.answer)
            for i, s in zip(items, (1.0, 1.0, 1.0, 0.0))]
    agg = a.aggregate(rows)
    assert agg["MMA"] == 0.75 and agg["acc/audio/misaligned"] == 0.0 and agg["follows_other_modality"] == 1.0

def test_avconfusebench(tmp_path):
    touch(tmp_path / "confused_video/000001.mp4")
    wj(tmp_path / "avconfusebench_test_m1.json", [
        {"video_id": "000001", "question": "This is a video. Please answer:\n Is there a violin sound? \nYour answer can only be 'yes' or 'no'",
         "answer": "no", "instruments": "violin, acoustic_guitar", "instruments_len": "two"},
        {"video_id": "000002", "question": "Is there a piano sound?", "answer": "no", "instruments": "piano"}])
    a = get_adapter("avconfusebench")
    items = list(a.items(tmp_path))
    assert len(items) == 2 and items[0].options == ["Yes", "No"] and items[0].answer == "B"
    assert items[0].video.endswith("000001.mp4") and items[1].video is None
    assert a.score(items[0], "B") == 1.0 and a.score(items[0], "A") == 0.0
    agg = a.aggregate([{"task": "muted", "score": 0.0, "answer_pred": "A"}, {"task": "muted", "score": 1.0, "answer_pred": "B"}])
    assert agg["yes_rate"] == 0.5 and agg["muted_acc"] == 0.5

def test_avhbench(tmp_path):
    touch(tmp_path / "videos/00191.mp4")
    wj(tmp_path / "AVHBench_text.json", [
        {"video_id": "00191", "task": "Audio-driven Video Hallucination", "text": "Is the man visible?", "label": "No"},
        {"video_id": "00191", "task": "AV Matching", "text": "Are the contexts of audio and visual content matching?",
         "label": "Yes"},
        {"video_id": "00191", "task": "AV Captioning", "text": "Describe.", "label": "A man plays guitar."}])
    a = get_adapter("avhbench")
    items = list(a.items(tmp_path))
    assert len(items) == 2 and items[0].video.endswith("00191.mp4") and items[0].answer == "B"
    assert items[1].options == ["Yes", "No"] and items[1].answer == "A"
    assert a.score(items[0], "B") == 1.0 and a.score(items[1], "B") == 0.0
    rows = [{"task": "AV Matching", "score": 1.0, "answer_pred": "A", "answer_true": "A"},
            {"task": "AV Matching", "score": 0.0, "answer_pred": "A", "answer_true": "B"},
            {"task": "Audio-driven Video Hallucination", "score": 1.0, "answer_pred": "B", "answer_true": "B"}]
    agg = a.aggregate(rows)
    assert agg["task/AV Matching"] == 0.5 and agg["yes_rate/AV Matching"] == 1.0 and agg["AVH"] == 0.75