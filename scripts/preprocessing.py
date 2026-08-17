import os
import pandas as pd
import re
import xml.etree.ElementTree as ET


CODE_MAP = {
    "eng": "en",
    "lat": "la",
    "por": "pt",
    "grc": "gr",
}

def construct_doc_dataset(file_path, lang, split):
    """
    Concatenate multiple sentence elements into one document element.
    Adjusts word alignment indices to account for accumulated word counts.
    """

    df = pd.read_json(file_path, lines=True)

    doc_rows = []

    for doc_id, group in df.groupby("doc_id", sort=False):

        text_a_parts = []
        text_b_parts = []
        sure_parts = []
        possible_parts = []

        offset_a = 0
        offset_b = 0

        for _, row in group.iterrows():

            text_a = row["text_a"].strip()
            text_b = row["text_b"].strip()

            tokens_a = text_a.split()
            tokens_b = text_b.split()

            text_a_parts.append(text_a)
            text_b_parts.append(text_b)

            # shift alignment indices
            def shift_align(align_string):
                if pd.isna(align_string) or not isinstance(align_string, str) or align_string.strip() == "":
                    return []

                shifted = []
                for pair in align_string.split():
                    i, j = pair.split("-")

                    i = int(i)
                    j = int(j)

                    # preserve NULL alignments (-1)
                    new_i = i + offset_a if i >= 0 else -1
                    new_j = j + offset_b if j >= 0 else -1

                    shifted.append(f"{new_i}-{new_j}")

                return shifted

            sure_parts.extend(shift_align(row["sure_align"]))
            possible_parts.extend(shift_align(row["possible_align"]))

            offset_a += len(tokens_a)
            offset_b += len(tokens_b)

        doc_rows.append({
            "sent_id": doc_id,   # document-level element keeps doc_id as sent_id
            "doc_id": doc_id,
            "lang": lang,
            "text_a": " ".join(text_a_parts),
            "text_b": " ".join(text_b_parts),
            "sure_align": " ".join(sure_parts),
            "possible_align": " ".join(possible_parts),
        })

    doc_df = pd.DataFrame(doc_rows)

    out_dir = f"data/documents/{lang}"
    os.makedirs(out_dir, exist_ok=True)

    doc_df.to_json(
        f"{out_dir}/{split}.json",
        orient="records",
        lines=True,
        force_ascii=False,
    )

    print(f"✔ Finished {lang} {split} ({len(doc_df)} documents)")


def convert_to_zero_based(alignment_list):
    converted = []
    for pair in alignment_list:

        if "-" not in pair:
            continue

        try:
            i_str, j_str = pair.rsplit("-", 1)
            i = int(i_str)
            j = int(j_str)
        except ValueError:
            continue

        # skip NULL alignments and any alignment that would become -1
        if i-1 < 0 or j-1 < 0:
            continue

        converted.append(f"{i-1}-{j-1}")

    return converted


def convert_alignment_string(s):
    if s is None or s.strip() == "":
        return ""
    return " ".join(
        f"{int(i)-1}-{int(j)-1}"
        for i, j in (pair.split("-") for pair in s.split())
    )


def encz(pair_dir):
    
    rows = []
    lang_code = "en-cz"

    for folder in os.listdir(pair_dir):
        folder_path = os.path.join(pair_dir, folder)

        for file in os.listdir(folder_path):
            file_path = os.path.join(folder_path, file)

            if file_path.endswith(".z.wa") or file_path.endswith(".p.wa") or file_path.endswith(".j.wa") or "pcedt" in file_path:
                continue

            tree = ET.parse(file_path)
            root = tree.getroot()

            english_sentences = [sentence.text for sentence in root.iter('english')]
            czech_sentences = [sentence.text for sentence in root.iter('czech')]

            sure = [sentence.text for sentence in root.iter('sure')]
            possible = [sentence.text for sentence in root.iter('possible')]

            sure = [convert_alignment_string(s) for s in sure]
            possible = [convert_alignment_string(p) for p in possible]

            sent_ids = [s.attrib["id"] for s in root.findall("s")]
            doc_ids =[s.attrib["id"].split("-")[0] for s in root.findall("s")]

            for line1, line2, s, p, sent_id, doc_id in zip(english_sentences, czech_sentences, sure, possible, sent_ids, doc_ids):
                rows.append({
                    "sent_id": sent_id,
                    "doc_id": doc_id,
                    "lang": lang_code,
                    "text_a": line1,
                    "text_b": line2,
                    "sure_align": s,
                    "possible_align": p,
                })
    
    df = pd.DataFrame(rows)

    out_dir = f"data/sentences/{lang_code}"
    os.makedirs(out_dir, exist_ok=True)

    split = "test" # the en-cz dataset is treated fully as a test set
    
    df.to_json(
        f"{out_dir}/{split}.json",
        orient="records",
        lines=True,
        force_ascii=False,
    )

    print(f"✔ Finished {lang_code} {split} ({len(df)} sentences)")



def enzh(pair_dir):
    dev_files = []
    test_files = []

    for file in os.listdir(pair_dir):
        path = os.path.join(pair_dir, file)
        if os.path.basename(file).startswith('.'):
            continue
        if "dev" in file:
            for f in os.listdir(path):
                if os.path.basename(f).startswith('.'):
                    continue
                dev_files.append(os.path.join(path, f))
        elif "tst" in file:
            for f in os.listdir(path):
                if os.path.basename(f).startswith('.'):
                    continue
                test_files.append(os.path.join(path, f))

    
    def handle_splits(files, split):

        rows = []

        align_file = None
        english_file = None
        chinese_file = None

        for file in files:
            if ".wa" in os.path.basename(file):
                align_file = file
            elif ".e" in os.path.basename(file):
                english_file = file
            elif ".f" in os.path.basename(file):
                chinese_file = file

        if not (align_file and english_file and chinese_file):
            raise ValueError(f"Missing files for split {split}")

        lang_code = "en-zh"

        with (
                open(align_file, "r", encoding="utf-8") as a,
                open(english_file, "r", encoding="latin-1") as f1,
                open(chinese_file, "r", encoding="utf-8") as f2,
            ):

            a_lines = a.readlines()
            f1_lines = f1.readlines()
            f2_lines = f2.readlines()

            doc_counter = 1
            sent_counter = 1

            for i, (align_line, line1, line2) in enumerate(zip(a_lines, f1_lines, f2_lines)):
                

                align_line = align_line.strip()
                line1 = line1.strip()
                line2 = line2.strip()

                if len(f1_lines) > i+1:
                    if f1_lines[i+1].startswith("xinhua news agency ,") and f2_lines[i+1].startswith("新华社") or f1_lines[i+1].startswith("( afp ,") and f2_lines[i+1].startswith("( 法新社") :
                        doc_counter += 1
                        sent_counter = 1
                
                doc_id = f"{lang_code}-{doc_counter}"

                sent_id = f"{doc_id}-{sent_counter}"
                sent_counter += 1


                sure = " ".join("-".join(s.split("-")[::-1]) for s in convert_to_zero_based([wa.replace(":", "-").replace("/1", "") for wa in align_line.split() if wa.endswith("/1")]))
                possible = " ".join("-".join(p.split("-")[::-1]) for p in convert_to_zero_based([wa.replace(":", "-").replace("/0", "") for wa in align_line.split() if wa.endswith("/0")]))

                rows.append({
                    "sent_id": sent_id,
                    "doc_id": doc_id,
                    "lang": lang_code,
                    "text_a": line1,
                    "text_b": line2,
                    "sure_align": sure,
                    "possible_align": possible,
                })

        df = pd.DataFrame(rows)

        out_dir = f"data/sentences/{lang_code}"
        os.makedirs(out_dir, exist_ok=True)

        df.to_json(
            f"{out_dir}/{split}.json",
            orient="records",
            lines=True,
            force_ascii=False,
        )

        print(f"✔ Finished {lang_code} {split} ({len(df)} sentences)")

    handle_splits(dev_files, "dev")
    handle_splits(test_files, "test")


def enrofr(pair_dir):
    dev_files = [os.path.join(pair_dir, "trial", file) for file in os.listdir(os.path.join(pair_dir, "trial"))]
    test_files = [os.path.join(pair_dir, "test", file) for file in os.listdir(os.path.join(pair_dir, "test"))]
    test_files.append(os.path.join(pair_dir, "answers/test.wa.nonullalign"))


    def handle_splits_ro(files, split):
        
        rows = []

        align_file = []
        english_files = []
        romanian_files = []

        # detect files
        for file in files:
            if ".wa" in os.path.basename(file):
                align_file.append(file)
            elif ".e" in os.path.basename(file):
                english_files.append(file)
            elif ".r" in os.path.basename(file) or ".f" in os.path.basename(file):
                romanian_files.append(file)

        lang_code = "en-ro" if ".r" in os.path.basename(file) or ".r" in romanian_files[0] else "en-fr"

        sentence_align_map = {}

        with open(align_file[0], "r", encoding="utf-8") as a:
            for line in a:
                split_line = line.strip().split()
                sent_id = split_line[0]
                word_align = "-".join(split_line[1:3])
                s_or_p = split_line[-1]

                if not sent_id in sentence_align_map:
                    sentence_align_map[f'{sent_id}'] = {
                        "sure": [],
                        "possible": []
                    }
                    if s_or_p == "S":
                        sentence_align_map[f'{sent_id}']['sure'].append(word_align)
                    else:
                        sentence_align_map[f'{sent_id}']['possible'].append(word_align)

                else:
                    if s_or_p == "S":
                        sentence_align_map[f'{sent_id}']['sure'].append(word_align)
                    else:
                        sentence_align_map[f'{sent_id}']['possible'].append(word_align)
        
        if split == "test" and not "French" in english_files[0]:
            def extract_num(path):
                filename = os.path.basename(path)
                m = re.search(r'\.(\d+)(?=\.)', filename)
                if not m:
                    raise ValueError(f"Could not extract number from filename: {path}")
                return int(m.group(1))

            english_files = sorted(english_files, key=extract_num)
            romanian_files = sorted(romanian_files, key=extract_num)

            # optional safety check
            assert [extract_num(f) for f in english_files] == [extract_num(f) for f in romanian_files], \
                "English and Romanian files are not aligned"
        
        if "French" in english_files[0]:
            encoding = "latin-1"
        else:
            encoding = "utf-8"

        for english_file, romanian_file in zip(english_files, romanian_files):
            # open safely
            with (
                open(english_file, "r", encoding=encoding) as f1,
                open(romanian_file, "r", encoding=encoding) as f2,
            ):
                for i, (line1, line2) in enumerate(zip(f1, f2)):

                    doc_id = os.path.basename(english_file).strip(".re").replace(".", "-")
                    
                    pattern = r"<s\s+snum=(\d+)>\s*(.*?)\s*</s>"
                    
                    for snum, text in re.findall(pattern, line1):
                        snum1 = snum
                        text1 = text

                    for snum, text in re.findall(pattern, line2):
                        snum2 = snum
                        text2 = text

                    assert snum1 == snum2, f"snum mismatch: {snum1} != {snum2}"

                    sent_id = f"{doc_id}-{snum1}"

                    line1 = text1.strip()
                    line2 = text2.strip()

                    if "en-ro" == lang_code:
                        sure = " ".join("-".join(s.split("-")[::-1]) for s in convert_to_zero_based(sentence_align_map[snum1]['sure'])) 
                        possible = " ".join("-".join(p.split("-")[::-1]) for p in convert_to_zero_based(sentence_align_map[snum1]['possible'])) 
                    else:
                        sure = " ".join(convert_to_zero_based(sentence_align_map[snum1]['sure']))
                        possible = " ".join(convert_to_zero_based(sentence_align_map[snum1]['possible']))

                    rows.append({
                        "sent_id": sent_id,
                        "doc_id": doc_id,
                        "lang": lang_code,
                        "text_a": line1,
                        "text_b": line2,
                        "sure_align": sure,
                        "possible_align": possible,
                    })

        df = pd.DataFrame(rows)

        out_dir = f"data/sentences/{lang_code}"
        os.makedirs(out_dir, exist_ok=True)

        df.to_json(
            f"{out_dir}/{split}.json",
            orient="records",
            lines=True,
            force_ascii=False,
        )

        print(f"✔ Finished {lang_code} {split} ({len(df)} sentences)")


    # run both splits
    dev_df = handle_splits_ro(dev_files, "dev")
    test_df = handle_splits_ro(test_files, "test")


def enja(pair_dir):
    # this builds on the existing test and dev splits, which concatenate different wikipedia articles into one
    # if each wikipedia article is should be considered individually, the numbered files should be used in teh raw data folder instead of teh dev/test ones    dev_files = []
    dev_files = []
    test_files = []
    individual_files = []

    for file in os.listdir(pair_dir):
        path = os.path.join(pair_dir, file)
        if "dev" in file:
            dev_files.append(path)
        elif "test" in file:
            test_files.append(path)
        elif "-0" in file:
            individual_files.append(path)

    def handle_splits(test_files, dev_files, individual_files):

        rows_test = []
        rows_dev = []

        align_files = []
        english_files = []
        japanese_files = []

        # detect files
        for file in individual_files:
            if "align" in os.path.basename(file):
                align_files.append(file)
            elif "english" in os.path.basename(file):
                english_files.append(file)
            elif "japanese" in os.path.basename(file):
                japanese_files.append(file)

        if not (align_files and english_files and japanese_files):
            raise ValueError(f"Missing files for split {split}")

        lang_code = "en-ja"

        # open safely
        with open("raw_data/kftt-alignments/data/english-dev.txt", "r", encoding="utf-8") as f:
            eng_dev_dexts = f.read()
        with open("raw_data/kftt-alignments/data/japanese-dev.txt", "r", encoding="utf-8") as f:
            jpn_dev_texts = f.read()
        with open("raw_data/kftt-alignments/data/english-test.txt", "r", encoding="utf-8") as f:
            eng_test_texts = f.read()
        with open("raw_data/kftt-alignments/data/japanese-test.txt", "r", encoding="utf-8") as f:
            jpn_test_texts = f.read()
        
        for align_file in align_files:
            english_file = "/".join(align_file.split("/")[:-1]) + "/" + align_file.split("/")[-1].replace("align", "english")
            japanese_file = "/".join(align_file.split("/")[:-1]) + "/" + align_file.split("/")[-1].replace("align", "japanese")
            text_id = os.path.basename(align_file).replace("align", "").replace(".txt", "").replace("-", "")

            with (
                open(align_file, "r", encoding="utf-8") as a,
                open(english_file, "r", encoding="utf-8") as f1,
                open(japanese_file, "r", encoding="utf-8") as f2,
            ):
                align_text = a.read()
                english_text = f1.read()
                japanese_text = f2.read()

                if english_text in eng_dev_dexts and japanese_text in jpn_dev_texts:
                    split = "dev"
                elif english_text in eng_test_texts and japanese_text in jpn_test_texts:
                    split = "test"
                else:
                    raise ValueError(f"Text {text_id} not found in dev or test texts")
                print(split)

                for i, (align_line, line1, line2) in enumerate(zip(align_text.splitlines(), english_text.splitlines(), japanese_text.splitlines())):

                    doc_id = f"{lang_code}-{text_id}"

                    sent_id = f"{doc_id}-{i}"
                    
                    align_line = align_line.strip()

                    sure = " ".join(["-".join(_.split("-")[::-1]) for _ in align_line.split()])

                    if split == "dev":
                        rows_dev.append({
                        "sent_id": sent_id,
                        "doc_id": doc_id,
                        "lang": lang_code,
                        "text_a": line1,
                        "text_b": line2,
                        "sure_align": sure,
                        "possible_align": None,
                    })
                    else:
                        rows_test.append({
                            "sent_id": sent_id,
                            "doc_id": doc_id,
                            "lang": lang_code,
                            "text_a": line1,
                            "text_b": line2,
                            "sure_align": sure,
                            "possible_align": None,
                        })

        df_test = pd.DataFrame(rows_test)
        df_dev = pd.DataFrame(rows_dev)

        out_dir = f"data/sentences/{lang_code}"
        os.makedirs(out_dir, exist_ok=True)

        df_test.to_json(
            f"{out_dir}/test.json",
            orient="records",
            lines=True,
            force_ascii=False,
        )

        df_dev.to_json(
            f"{out_dir}/dev.json",
            orient="records",
            lines=True,
            force_ascii=False,
        )

        print(f"✔ Finished {lang_code} test ({len(df_test)} sentences)")
        print(f"✔ Finished {lang_code} dev ({len(df_dev)} sentences)")

    handle_splits(dev_files, test_files, individual_files)
        


def xxfi(pair_dir):
    # TODO: merge test and dev set
    # TODO: bring them into the original order 
    # TODO: split them according to big number changes into documents
    pass

def xxgr(pair_dir):
    pair_name = os.path.basename(pair_dir)  
    lang1, lang2 = pair_name.split("-")

    # Identify which one is Greek
    if lang1 == "grc":
        greek = lang1
        other = lang2
    elif lang2 == "grc":
        greek = lang2
        other = lang1
    else:
        raise ValueError("No Greek language found in pair.")

    # Format output language code (OTHER-GR)
    lang_code = f"{CODE_MAP[other]}-{CODE_MAP[greek]}"

    alignment_file = os.path.join(pair_dir, f"alignment_{lang1}_{lang2}.txt")
    file1 = os.path.join(pair_dir, f"{lang1}.txt")
    file2 = os.path.join(pair_dir, f"{lang2}.txt")

    rows = []

    with (
        open(alignment_file, "r", encoding="utf-8") as a,
        open(file1, "r", encoding="utf-8") as f1,
        open(file2, "r", encoding="utf-8") as f2,
    ):
        for i, (align_line, line1, line2) in enumerate(zip(a, f1, f2)):

            # Ensure text_a = non-Greek, text_b = Greek
            if lang1 == greek:
                greek_line = line1.strip()
                other_line = line2.strip()
            else:
                greek_line = line2.strip()
                other_line = line1.strip()

            doc_id = f"{lang_code}-1"
            sent_id = f"{doc_id}-{i}"

            align_line = align_line.strip()

            sure = " ".join(
                "-".join(s.strip("S").split("-")[::-1]) for s in align_line.split() if s.endswith("S")
            )
            possible = " ".join(
                "-".join(s.strip("P").split("-")[::-1]) for s in align_line.split() if s.endswith("P")
            )

            rows.append({
                "sent_id": sent_id,
                "doc_id": doc_id,
                "lang": lang_code,
                "text_a": other_line,
                "text_b": greek_line,
                "sure_align": sure,
                "possible_align": possible,
            })

    df = pd.DataFrame(rows)

    out_dir = f"data/sentences/{lang_code}"
    os.makedirs(out_dir, exist_ok=True)

    df.to_json(
        f"{out_dir}/full.json",
        orient="records",
        lines=True,
        force_ascii=False,
    )

    split_idx = int(len(df) * 0.25)

    dev_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    # dev (first 25%)
    dev_df.to_json(
        f"{out_dir}/dev.json",
        orient="records",
        lines=True,
        force_ascii=False,
    )

    # test (remaining 75%)
    test_df.to_json(
        f"{out_dir}/test.json",
        orient="records",
        lines=True,
        force_ascii=False,
    )

    print(f"✔ Finished {lang_code} full ({len(df)} sentences)")
    print(f"  ├─ dev:  {len(dev_df)}")
    print(f"  └─ test: {len(test_df)}")




def main():

    print("\n-----Sentence Datasets-----")
    # EN-CZ
    encz_path = [
        "raw_data/data",
        ]
    encz(encz_path[0])

    # EN-ZH
    enzh_path = [
        "raw_data/TsinghuaAlignmentEvalSet/v1",
        ]
    enzh(enzh_path[0])
    
    # EN-FR
    enfr_path = [
        "raw_data/English-French",
        ]
    enrofr(enfr_path[0])

    # EN-RO
    enro_path = [
        "raw_data/Romanian-English",
        ]
    enrofr(enro_path[0])

    # EN-JA
    enja_path = [
        "raw_data/kftt-alignments/data"
        ]
    enja(enja_path[0])


    # XX-FI
    # TODO

    # LA-GR
    # The Ugarit release also contains grc-eng and grc-por; only grc-lat is
    # used in the paper, so the other two are not built.
    xxgr("raw_data/Alignment-Gold-Standards/grc-lat")

    print("\n-----Document Datasets-----")

    s_path = "data/sentences"
    
    for lang in os.listdir(s_path):
        lang_path = os.path.join(s_path, lang)
        for file in os.listdir(lang_path):
            file_path = os.path.join(lang_path, file)
            if "full" in file:
                continue
            else:
                split = os.path.basename(file_path).replace(".json", "")
                construct_doc_dataset(file_path, lang, split)

if __name__ == "__main__":
    main()