"""Chest X-ray reading practice and annotation (NIH ChestX-ray14).
Single images are read from the remote zips with HTTP range requests."""
import base64, io, json, random, struct, time, uuid, zipfile, zlib
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import pandas as pd
import requests
import streamlit as st
from huggingface_hub import HfFileSystem, hf_hub_download
from PIL import Image, ImageDraw
from streamlit_image_coordinates import streamlit_image_coordinates

REPO = "alkzar90/NIH-Chest-X-ray-dataset"
CHUNK_SIZE, PREFETCH_WHEN, SHARDS = 20, 7, 12
FOLDER = "segmentation_results"
# English id (saved to files) -> Russian name
RU = {"No Finding": "Без патологии", "Atelectasis": "Ателектаз",
      "Cardiomegaly": "Кардиомегалия", "Effusion": "Плевральный выпот",
      "Infiltration": "Инфильтрация", "Mass": "Объёмное образование",
      "Nodule": "Узел", "Pneumonia": "Пневмония", "Pneumothorax": "Пневмоторакс",
      "Consolidation": "Консолидация", "Edema": "Отёк", "Emphysema": "Эмфизема",
      "Fibrosis": "Фиброз", "Pleural_Thickening": "Утолщение плевры", "Hernia": "Грыжа"}
LABELS = list(RU)

# key: (English, Russian)
TEXT = {
 "title": ("Chest X-ray practice", "Тренажёр рентгенограмм грудной клетки"),
 "help": ("Choose every finding you see. To mark an abnormality, press “Select the area”, drag a box, choose its label and add it. Then check your answer. Your answers and areas are saved anonymously to help train models.",
          "Выберите все патологии, которые видите. Чтобы отметить патологию, нажмите «Выделить область», обведите её рамкой, выберите метку и добавьте. Затем проверьте ответ. Ваши ответы и области сохраняются анонимно для обучения моделей."),
 "loading": ("Loading images...", "Загрузка изображений..."),
 "load_error": ("Couldn’t load the data.", "Не удалось загрузить данные."),
 "retry": ("Try again", "Повторить"),
 "status": ("Round {r}. Image {i} of {n}. Score: {c} of {t}", "Круг {r}. Снимок {i} из {n}. Счёт: {c} из {t}"),
 "pick": ("Findings on this image", "Патологии на снимке"),
 "select": ("Select the area", "Выделить область"),
 "cancel": ("Stop selecting", "Закончить выделение"),
 "drag": ("Press and drag over the abnormality.", "Зажмите кнопку мыши и обведите патологию."),
 "area_label": ("Label for this area", "Метка для этой области"),
 "choose": ("Choose a label", "Выберите метку"),
 "add": ("Add area", "Добавить область"),
 "remove": ("Remove", "Удалить"),
 "check": ("Check answer", "Проверить ответ"),
 "conflict": ("“No Finding” can’t be combined with findings or areas.", "«Без патологии» нельзя сочетать с патологиями или областями."),
 "correct": ("Correct: ", "Верно: "),
 "truth": ("Dataset label: ", "Метка в наборе данных: "),
 "found": ("You found: ", "Вы нашли: "),
 "missed": ("You missed: ", "Вы пропустили: "),
 "extra": ("Not in the label: ", "Нет в метке: "),
 "saved": ("Your answer was saved.", "Ваш ответ сохранён."),
 "unsaved": ("Your answer couldn’t be saved yet. It will be retried with your next answer while this page stays open.",
             "Пока не удалось сохранить ответ. Попытка повторится при следующем ответе, если не закрывать страницу."),
 "next": ("Next image", "Следующий снимок"),
 "footer": ("Labels were extracted from radiology reports and contain errors. For practice only. Data: NIH Clinical Center, https://nihcc.app.box.com/v/ChestXray-NIHCC (Wang et al., CVPR 2017).",
            "Метки извлечены из рентгенологических заключений и содержат ошибки. Только для тренировки. Данные: NIH Clinical Center, https://nihcc.app.box.com/v/ChestXray-NIHCC (Wang et al., CVPR 2017)."),
}


@lru_cache(maxsize=1)
def load_labels():
    path = hf_hub_download(REPO, "data/Data_Entry_2017_v2020.csv", repo_type="dataset")
    df = pd.read_csv(path)
    return dict(zip(df["Image Index"], df["Finding Labels"].str.split("|")))


def zip_path(shard):
    return f"datasets/{REPO}/data/images/images_{shard:03d}.zip"


@lru_cache(maxsize=SHARDS)
def shard_index(shard):
    """filename -> ZipInfo, read once per server from the zip's index."""
    with HfFileSystem().open(zip_path(shard), "rb", block_size=2**20) as f:
        with zipfile.ZipFile(f) as z:
            return {i.filename.split("/")[-1]: i for i in z.infolist()}


@lru_cache(maxsize=2)
def round_order(seed, rnd, n):
    order = list(range(n))
    random.Random(f"{seed}-{rnd}").shuffle(order)
    return order


def fetch_image(name, position):
    # The zips hold the sorted files in order: 4999, then 10000 each
    guess = 1 if position < 4999 else 2 + (position - 4999) // 10000
    for shard in [guess] + [s for s in range(1, SHARDS + 1) if s != guess]:
        info = shard_index(shard).get(name)
        if info:
            break
    else:
        raise KeyError(name)
    start = info.header_offset
    raw = HfFileSystem().cat_file(zip_path(shard), start=start,
                                  end=start + info.compress_size + 1024)
    name_len, extra_len = struct.unpack("<HH", raw[26:30])
    begin = 30 + name_len + extra_len
    data = raw[begin:begin + info.compress_size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    if zlib.crc32(data) != info.CRC:
        raise IOError(f"Damaged download: {name}")
    return name, data


def load_chunk(seed, start):
    """Images number start..start+19 of this user's endless random sequence."""
    names = sorted(load_labels())
    jobs = []
    for k in range(start, start + CHUNK_SIZE):
        rnd, i = divmod(k, len(names))
        pos = round_order(seed, rnd, len(names))[i]
        jobs.append((names[pos], pos))
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(lambda j: fetch_image(*j), jobs))


@st.cache_resource
def worker_pool():
    return ThreadPoolExecutor(max_workers=4)


def save_record(rec):
    """Append one JSON line to segmentation_results/<image>.txt on GitHub."""
    url = (f"https://api.github.com/repos/{st.secrets['GITHUB_REPO']}/contents/"
           f"{FOLDER}/{rec['image'].rsplit('.', 1)[0]}.txt")
    head = {"Authorization": f"Bearer {st.secrets['GITHUB_TOKEN']}",
            "Accept": "application/vnd.github+json"}
    branch = st.secrets.get("GITHUB_BRANCH", "results")
    for attempt in range(5):
        old = requests.get(url, headers=head, params={"ref": branch}, timeout=20)
        if old.status_code not in (200, 404):
            old.raise_for_status()
        found = old.status_code == 200
        text = base64.b64decode(old.json()["content"]).decode() if found else ""
        if rec["response_id"] not in text:
            text += json.dumps(rec, ensure_ascii=False) + "\n"
        body = {"message": f"response for {rec['image']}", "branch": branch,
                "content": base64.b64encode(text.encode()).decode()}
        if found:
            body["sha"] = old.json()["sha"]
        new = requests.put(url, headers=head, json=body, timeout=20)
        if new.status_code in (409, 422) and attempt < 4:  # someone else wrote first
            time.sleep(random.random() * 2)
            continue
        new.raise_for_status()
        return


def flush_pending():
    try:
        while s.unsaved:
            save_record(s.unsaved[0])
            s.unsaved.pop(0)
    except Exception as e:
        print("save failed:", e)


s = st.session_state
if "lang" not in s:
    s.lang = "RUS" if st.query_params.get("lang") == "RUS" else "ENG"
    try:
        s.seed = int(st.query_params.get("seed", random.randrange(10**9)))
        s.n = max(0, int(st.query_params.get("n", 0)))
    except ValueError:
        s.seed, s.n = random.randrange(10**9), 0
    s.user, s.unsaved = uuid.uuid4().hex, []
    s.queue, s.next_job, s.correct, s.total = [], None, 0, 0
    s.current = None


def t(key):
    return TEXT[key][s.lang == "RUS"]


def show(label):
    return RU[label] if s.lang == "RUS" else label.replace("_", " ")


def names_of(items):
    return ", ".join(show(x) for x in sorted(items))


st.set_page_config(page_title="X-ray / Рентген", page_icon="🩻")
st.radio("Language / Язык", ["ENG", "RUS"], horizontal=True, key="lang")
st.title(t("title"))
st.write(t("help"))

# Get the current image, taking the next chunk when the queue is empty
try:
    with st.spinner(t("loading")):
        labels = load_labels()
        if not s.queue:
            job, s.next_job = s.next_job, None
            s.queue = job.result() if job else load_chunk(s.seed, s.n)
except Exception as e:
    st.error(f"{t('load_error')} ({e})")
    st.button(t("retry"))
    st.stop()

if s.next_job is None and len(s.queue) <= PREFETCH_WHEN:
    s.next_job = worker_pool().submit(load_chunk, s.seed, s.n + len(s.queue))
st.query_params.update(lang=s.lang, seed=s.seed, n=s.n)

name, data = s.queue[0]
truth = labels[name]
if s.current != s.n:  # new image: reset per-image state
    s.current, s.answered, s.selecting = s.n, False, False
    s.areas, s.pending, s.last_drag, s.picks = [], None, None, []

rnd, i = divmod(s.n, len(labels))
st.caption(t("status").format(r=rnd + 1, i=i + 1, n=len(labels), c=s.correct, t=s.total))

image = Image.open(io.BytesIO(data)).convert("RGB")
canvas = image.copy()
draw = ImageDraw.Draw(canvas)
for num, a in enumerate(s.areas, 1):
    draw.rectangle(a["box"], outline="red", width=4)
    draw.text((a["box"][0] + 8, a["box"][1] + 8), str(num), fill="red", font_size=32)
if s.pending:
    draw.rectangle(s.pending, outline="yellow", width=4)

if s.selecting and not s.answered:
    st.info(t("drag"))
    v = streamlit_image_coordinates(canvas, key=f"drag_{s.n}", width="stretch",
                                    click_and_drag=True, cursor="crosshair",
                                    image_format="JPEG", jpeg_quality=92)
    if v and "x1" in v and v["unix_time"] != s.last_drag:
        s.last_drag = v["unix_time"]
        kx, ky = image.width / v["width"], image.height / v["height"]
        clip = lambda val, top: max(0, min(round(val), top))
        x1, x2 = sorted(clip(v[k] * kx, image.width) for k in ("x1", "x2"))
        y1, y2 = sorted(clip(v[k] * ky, image.height) for k in ("y1", "y2"))
        if x2 - x1 > 5 and y2 - y1 > 5:
            s.pending = [x1, y1, x2, y2]
            st.rerun()
else:
    st.image(canvas, width="stretch")

if not s.answered:
    if st.button(t("cancel" if s.selecting else "select")):
        s.selecting, s.pending = not s.selecting, None
        st.rerun()
    if s.pending:
        area = st.selectbox(t("area_label"), LABELS[1:], index=None, format_func=show,
                            placeholder=t("choose"), key=f"area_{s.n}_{s.last_drag}")
        if st.button(t("add"), disabled=area is None):
            s.areas.append({"box": s.pending, "label": area})
            s.pending = None
            st.rerun()

for num, a in enumerate(s.areas):
    left, right_col = st.columns([4, 1])
    left.write(f"{num + 1}. {show(a['label'])}")
    if not s.answered and right_col.button(t("remove"), key=f"rm_{s.n}_{num}"):
        s.areas.pop(num)
        st.rerun()

# default=s.picks keeps the selection when the language changes
picked = st.pills(t("pick"), LABELS, selection_mode="multi", format_func=show,
                  default=s.picks, key=f"pick_{s.n}_{s.lang}", disabled=s.answered)
s.picks = list(picked)
chosen = set(picked) | {a["label"] for a in s.areas}

if not s.answered:
    # A drawn but unlabelled box must be added or cancelled first
    if st.button(t("check"), type="primary", disabled=not chosen or bool(s.pending)):
        if "No Finding" in chosen and len(chosen) > 1:
            st.warning(t("conflict"))
        else:
            s.answered, s.selecting = True, False
            s.total += 1
            s.correct += chosen == set(truth)
            s.unsaved.append({
                "response_id": uuid.uuid4().hex, "user": s.user,
                "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "image": name, "image_size": list(image.size),
                "true_labels": truth, "user_labels": sorted(chosen),
                "areas": [{"label": a["label"], **dict(zip(("x1", "y1", "x2", "y2"), a["box"]))}
                          for a in s.areas]})
            flush_pending()
            st.rerun()
else:
    right = set(truth)
    if right == chosen:
        st.success(t("correct") + names_of(right))
    else:
        st.error(t("truth") + names_of(right))
        for key, items in (("found", right & chosen), ("missed", right - chosen),
                           ("extra", chosen - right)):
            if items:
                st.write(t(key) + names_of(items))
    if s.unsaved:
        st.warning(t("unsaved"))
    else:
        st.caption(t("saved"))
    if st.button(t("next"), type="primary"):
        s.queue.pop(0)
        s.n += 1
        st.rerun()

st.caption(t("footer"))
