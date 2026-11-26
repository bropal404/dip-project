# OWNER: Gopal
"""Fetch the real-image test sets (scanned forms, mixed-content pages, GUI screenshots).

Usage:
    uv sync --extra realdata
    uv run python -m scripts.real_datasets                # writes data/real/ and data/manifest_real.csv
    uv run python -m scripts.real_datasets --no-download  # only rebuild from data/real/raw/

Three public datasets. Every source image is pinned by its SHA-256 (recorded 2026-11-26), and a
mismatch raises. The selection rules were fixed before any codec was run on these images:

  scan        FUNSD (Jaume et al., ICDAR-OST 2019): real scanned business forms, 8-bit grey,
              ~760x1000. Test = the official test split (all 50). Calibration = first 6 training
              images by file name. Regions: word boxes from the annotations = text, rest = background.
  mixed_page  DocLayNet-small (Pfitzmann et al., KDD 2022; CDLA-Permissive-1.0): rendered PDF pages
              (1025x1025 PNG, cropped to 1024x1024) that contain BOTH a Picture and a Text box.
              Test = all 4 such pages of the test split + the first 26 of the train split (row
              order). Calibration = the first 6 of the validation split. Regions: Picture boxes =
              picture, every other layout box (text, title, list, table, caption, ...) = text.
  screenshot  ScreenSpot-v2 (Wu et al., 2024; Apache-2.0): real mobile / web / desktop screenshots.
              Per platform, files are ordered by SHA-1 of their name; files that are not really PNG
              (some are JPEG renamed to .png, i.e. already lossy) are skipped; the first 2 are
              calibration, the next 10 test. Images are centre-cropped to at most 1024x1024 to keep
              the sweep tractable. No region annotations (the dataset labels single UI elements only).

Region masks are uint8 PNGs (0 background, 1 text, 2 picture) on the image grid, referenced by the
manifest's "regions" column; evaluation reports PSNR/SSIM inside each region. The masks come from
the datasets' own human annotations, independent of the codec's block classifier.

The sets live in their own manifest so `scripts.calibrate` (which pools every calibration row of
data/manifest.csv) and the main results are unchanged: codec parameters stay frozen at their
Kodak + synthetic-text calibration, so these images are a held-out external validation.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.make_dataset import write_manifest

FUNSD_URL = "https://guillaumejaume.github.io/FUNSD/dataset.zip"
FUNSD_ZIP_SHA256 = "c31735649e4f441bcbb4fd0f379574f7520b42286e80b01d80b445649d54761f"
DOCLAYNET_URL = (
    "https://huggingface.co/datasets/pierreguillou/DocLayNet-small/resolve/"
    "d4cbef6928ebb663cacb7311a7c267b569a54f13/DocLayNet_2022.08_processed_on_2023.01/{split}/0000.parquet"
)
DOCLAYNET_PARQUET_SHA256 = {
    "validation": "b234cfbd4271d81ba99dcc8f3876236fa38afbc0a03841e8921ddf187f7c43c6",
    "test": "75ca6dfa06a6afb32d5bd21e1ab8efa363310c631451612e23e2b3f3747eea10",
    "train": "76524c884c97165469a1d2150e21e6455ef4643549d7200fae6281b56e076fc9",
}
DOCLAYNET_PICTURE = 6  # category index of "Picture" in DocLayNet-small
SCREENSPOT_URL = (
    "https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/resolve/"
    "5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c/screenspotv2_image.zip"
)
MAX_SIDE = 1024
BACKGROUND, TEXT, PICTURE = 0, 1, 2
MANIFEST_REAL_COLUMNS = ["path", "category", "split", "reference", "regions"]

FUNSD_IMAGES = {  # (split, file name in the zip) -> SHA-256 of the PNG
    (
        "calibration",
        "training_data/images/0000971160.png",
    ): "f9961d92c414ccbcc14fa6c0fa60ce47a0c61ed8e2f68d303b5af13f8c34010e",
    (
        "calibration",
        "training_data/images/0000989556.png",
    ): "3e63f3e4e9f57b9c9cb72ccc77be78adf0da303f3d8ca95a9ca9fab1fcb0ec52",
    (
        "calibration",
        "training_data/images/0000990274.png",
    ): "3a13512cba0bdc4e0201124bf9b2eb0500a109cbd9445323c38371f1e5656da2",
    (
        "calibration",
        "training_data/images/0000999294.png",
    ): "9fd682b07d802411e8e07691aeca8d1deb27d95fc4e16318fc056cdd56a20053",
    (
        "calibration",
        "training_data/images/0001118259.png",
    ): "965cba81a627d3a3345683854dd54ba930cdc33ce984066520aa5ac5f09a8f4d",
    (
        "calibration",
        "training_data/images/0001123541.png",
    ): "a15688a4fc2fb96eabae763c098c5348fcdfbbc80722670b16d90250feecf444",
    (
        "test",
        "testing_data/images/82092117.png",
    ): "279654591d7de3745e5efaf39d3be413baab267be7170082d1922690566c5ad1",
    (
        "test",
        "testing_data/images/82200067_0069.png",
    ): "c48d22b3c6692f8b1c08398d66fc9a3f9cc8b5bf0ff6641336228ae3cd117e23",
    (
        "test",
        "testing_data/images/82250337_0338.png",
    ): "5b5083f4127a00a212fcc5c1cbb580e9d1851180f4fbb888ca7c5911baa6da4f",
    (
        "test",
        "testing_data/images/82251504.png",
    ): "8fd472ccbdbd5349d8fbc6adf52311d69d47651a289b482b9850db20e9c43354",
    (
        "test",
        "testing_data/images/82252956_2958.png",
    ): "ec6f99f85a76659911e73871ca158240d6ac083088b5b88b337609c649e08772",
    (
        "test",
        "testing_data/images/82253058_3059.png",
    ): "4f017fd7a8dc63125cd4e7faafc3c97b8dc7cbef3a265e17878808dee489dda4",
    (
        "test",
        "testing_data/images/82253245_3247.png",
    ): "1023df93d5a35aba85c3ad232a4dbb9f6d8609068f5ec09f1c59a7e5738318d0",
    (
        "test",
        "testing_data/images/82253362_3364.png",
    ): "5348da0a6c2ba1a2703257ba6d70fccf55d9b36cebedd30a0b16cb5d92f10bb3",
    (
        "test",
        "testing_data/images/82254765.png",
    ): "a1c4c8af7510ee0e6c9683e8f404ad67d23ee6db01168d226c1b63a940a7551b",
    (
        "test",
        "testing_data/images/82491256.png",
    ): "502fd8142fba98fd13137e083a301e0a867329b79dd2591fc2c8044e0d8f1af7",
    (
        "test",
        "testing_data/images/82504862.png",
    ): "9a66fa4013bf93b9ba4e959feef7d6b2e278b714ca9d3d347b35aeb305b92626",
    (
        "test",
        "testing_data/images/82562350.png",
    ): "38330e56545f7ef03ccf67b22330388e21444b4935e058d447f42cf329f50bdb",
    (
        "test",
        "testing_data/images/82573104.png",
    ): "b0e9f8efecc27dd6445f849aace051078ecbb300b8c6440731d080c39697f18f",
    (
        "test",
        "testing_data/images/82837252.png",
    ): "8c7f9d964d5f71a8cc22d378292581f6e2437bbf818e6ddae7e44599ed4cf03d",
    (
        "test",
        "testing_data/images/83443897.png",
    ): "31c917bac04ed2a16c754ac75ef80ed923908c9837108d189c2c9b48e3aa6309",
    (
        "test",
        "testing_data/images/83553333_3334.png",
    ): "5811f1bc34e499edd7d6cf9fc7e1473b4bdb71005ec35ff5f6ba25ba1a6326c7",
    (
        "test",
        "testing_data/images/83573282.png",
    ): "fd29914a80290994db59fc3b2c2b601905d871902bc4a38ab56423180a973d33",
    (
        "test",
        "testing_data/images/83594639.png",
    ): "8e3c3a88b882d5b833779ede94e569243ec5ecbcf978da83c39222e58ef44264",
    (
        "test",
        "testing_data/images/83624198.png",
    ): "136a8c44dda39b96f80787cdba19c267088e8292c9c27cef24abe70f50de4e5a",
    (
        "test",
        "testing_data/images/83635935.png",
    ): "d6af7d1fd24ea1ef69f8ba6cfd1d8265f874333bda44ea1ecd5bd00bbd12b882",
    (
        "test",
        "testing_data/images/83641919_1921.png",
    ): "9ba2b62e5ed2e3c21c58939856198216118c39b916c34b7a8a9d1232db1e531d",
    (
        "test",
        "testing_data/images/83772145.png",
    ): "a889a7ef9c5b34b48d119c1347962ebf7cdc51786cf4d414060870a82e09d0d0",
    (
        "test",
        "testing_data/images/83823750.png",
    ): "0bb16e06d71a63455f3f6f72eb1e607e630591cbafba77ce887cefafff7a9052",
    (
        "test",
        "testing_data/images/83996357.png",
    ): "8263d0820d7740489455c0a938c4a58fbcd302f8ada9cad0fa2fa28983eb5a04",
    (
        "test",
        "testing_data/images/85201976.png",
    ): "37ce9025d5f7144730bcecbfef15deb74a954b844e43004802f69648b1977598",
    (
        "test",
        "testing_data/images/85240939.png",
    ): "8f7678261aea1a8bfbedca998f0e46e3280529dedfd742244a5332fba203ce3b",
    (
        "test",
        "testing_data/images/85540866.png",
    ): "eac1c0b5deb75dffa5418118227c50f417b8332058375ff4fe3d8a422f3c2017",
    (
        "test",
        "testing_data/images/85629964.png",
    ): "af4e7d5d04bc1fdc283e12a601f980293759ef957589f329f1686b0765553ce9",
    (
        "test",
        "testing_data/images/86075409_5410.png",
    ): "f411c20b0d7440bb4f6ce812eeaa1e3c0f60d4cab3d22e22faea3846f7bc5afb",
    (
        "test",
        "testing_data/images/86079776_9777.png",
    ): "69a71ffee24903961802e4a108a83411b11e15e1492516ab7a0eb70bdb02ee8a",
    (
        "test",
        "testing_data/images/86220490.png",
    ): "391c29fe036015e1c52d9ed0f065e35fc5d2054ab4285aa1123f8a269b79fef9",
    (
        "test",
        "testing_data/images/86230203_0206.png",
    ): "d541ea59a3f57c4b10c39372583c276def40245cea68aa9d00bfdcabe6588a36",
    (
        "test",
        "testing_data/images/86236474_6476.png",
    ): "e79ef6f7b31189ab480a0f986782e887a783285566af85d32a2e330ce1df8bf8",
    (
        "test",
        "testing_data/images/86244113.png",
    ): "3b4bc26bfa820f0ac95b0114522089d6e745e72f1d8d02a4b07ddeaee64db406",
    (
        "test",
        "testing_data/images/86263525.png",
    ): "694f4b61dd50eac22dffef45ee3d4dc3f0478bd608d81a21f7fdfcde2aa5ff3d",
    (
        "test",
        "testing_data/images/86328049_8050.png",
    ): "a099fce72084289ea6a424193d97270b60d3249938162a09778ae836d9c3f0b5",
    (
        "test",
        "testing_data/images/87086073.png",
    ): "bd10809b73420704f0695cf8279c2548db2f511605fc506ea41a4b403a66eedf",
    (
        "test",
        "testing_data/images/87093315_87093318.png",
    ): "3522b6f82fd8af414dabc099b286e5f4d956d698e9bbf8d21fb2f28ee8219916",
    (
        "test",
        "testing_data/images/87125460.png",
    ): "f720acb079a6762109c089bfed2991d68f751b25f0a87571a1ab3138981b2112",
    (
        "test",
        "testing_data/images/87137840.png",
    ): "4bb25c67c9ff493c0ac71528c468495d8fe58ba3f5cd1ad3213456e2f1989f2a",
    (
        "test",
        "testing_data/images/87147607.png",
    ): "ac0b4c9f380c1bf2e791b7ba7f9b29725473f6031c34241e5af5f3f3364f07a1",
    (
        "test",
        "testing_data/images/87332450.png",
    ): "ad4b7c6cf106b681606ce9f9638e75c016cc8d8d24ab817eeeb513ac5e49e405",
    (
        "test",
        "testing_data/images/87428306.png",
    ): "c0aac1939d6be0e593d33b0446594915ce4ed76f760cb12d48e20565fd86e959",
    (
        "test",
        "testing_data/images/87528321.png",
    ): "68c906a3871bfb7d1ed4a297db31d6ab69a83d51a7535bf155e8fa6b6d1e403b",
    (
        "test",
        "testing_data/images/87528380.png",
    ): "4f0bf949394bfbbc751a12571ad9608c312b6d1acc42b76005be308a669d2cbe",
    (
        "test",
        "testing_data/images/87594142_87594144.png",
    ): "f73cf198e50f7dd4b9336b4183d40601d8046bff37fa71dde6681f71300e2912",
    (
        "test",
        "testing_data/images/89856243.png",
    ): "ae62fe912bbbb5b1da6659385f45cfe0264a5feb472de264955e6a3b9565e1dc",
    (
        "test",
        "testing_data/images/91814768_91814769.png",
    ): "15b288e14f40ad8a59167ecbccf2ed43630d8d31f63befec049da66d4a8bed08",
    (
        "test",
        "testing_data/images/92380595.png",
    ): "f1a21dad23a7a06984ad8bf73fd15ee9370c1af18db1e04d2d15427865a8f394",
    (
        "test",
        "testing_data/images/93106788.png",
    ): "42fb592538da31f09fa026360d88ad22356cc2d7a0d5247b8cf3f6d068e734e6",
}
DOCLAYNET_PAGES = {  # (split, parquet split, row index) -> SHA-256 of the page PNG
    (
        "calibration",
        "validation",
        0,
    ): "1c5d2fdc566153ccde99436f16ff0ed048d0632d288b9927016af885a6d6bece",  # financial_reports
    (
        "calibration",
        "validation",
        7,
    ): "eebca94cbb77408ec16073ae0ee66ce89738889eea1a7f143ef5a2ab42d35dc5",  # laws_and_regulations
    (
        "calibration",
        "validation",
        10,
    ): "c1d3178a5e9fa924247a1350d5b126eb092f54047dfbf2cd57b15a0941b13b51",  # financial_reports
    (
        "calibration",
        "validation",
        17,
    ): "08edbb5877bc0fd211c6825dfceae8ba0d051b134e94d6fa131a00b6158fc9d3",  # laws_and_regulations
    (
        "calibration",
        "validation",
        24,
    ): "a2b4e61bcfcd0e6baa9814de07098cb040bed1771dcee597534ce0984b303c68",  # patents
    (
        "calibration",
        "validation",
        51,
    ): "d3790969e55139262bcd11939639d8bef3d464343135b10a00873cc12984a23f",  # patents
    (
        "test",
        "test",
        0,
    ): "57cbd5a48870fc1bb6a68d942c61d7b6080a77cff03ca3e30ab409aaaba7d22e",  # financial_reports
    (
        "test",
        "test",
        6,
    ): "a7dfc14f0f6e1084c27a0f38da406e9aca9664132145ffe16298ccf3daf0c77a",  # patents
    (
        "test",
        "test",
        22,
    ): "319174f089f36054cf82300a22597a86a73cb0bd771093f30e83e254073b3f3c",  # scientific_articles
    (
        "test",
        "test",
        40,
    ): "a20493dd9e793086a813144ecbaf7d74d53f3bcec0eeeb88e2b49c439b9cbda8",  # patents
    (
        "test",
        "train",
        33,
    ): "711026760392095f9a5aa5a10db7bb531e5023bd977b300eee4e0752a212f316",  # scientific_articles
    (
        "test",
        "train",
        60,
    ): "da21bf6409282de00df18474ca182e97474ac45d32799ad7d57b63c2696bb9d0",  # financial_reports
    (
        "test",
        "train",
        64,
    ): "4324359ed97285209304b9bd6aed053d1589894e814fd57c20dede29fa002b28",  # scientific_articles
    (
        "test",
        "train",
        65,
    ): "3d19504a45ef59536495f391a750b5326d051f4507cfd42b6296a229feb95ad9",  # scientific_articles
    (
        "test",
        "train",
        80,
    ): "8056de712ebc4e14bfed709a0c2a2541b8a1dada2b688dc77ddc9c6949a7ac1a",  # patents
    (
        "test",
        "train",
        93,
    ): "96a762a8f881bd7d604fad0a92cad5251881215e3df2b0240733b9b981a589ef",  # patents
    (
        "test",
        "train",
        107,
    ): "ddbd810132c36e94580c5abc1b6b3747732951d5a36d6c3fc038b2449d552abe",  # patents
    (
        "test",
        "train",
        110,
    ): "dbc4be669bf3021f81ac77e0c21d5bc88a46c389b4f617834d80bf5eafd0fb97",  # laws_and_regulations
    (
        "test",
        "train",
        124,
    ): "5b8609163d812cdaf9e351e721aea598ea782fe693da4106f1934abe2c13c9f3",  # laws_and_regulations
    (
        "test",
        "train",
        140,
    ): "3c06d95033aa9726708c56223d8f211ec1dd822b8380f1cb1e88a54ee780dea2",  # scientific_articles
    (
        "test",
        "train",
        144,
    ): "4754932bcf41fd2ee31b49ee970de82a73be0418e080017df378115874b8f0d6",  # scientific_articles
    (
        "test",
        "train",
        150,
    ): "e1ca12d9f3693bd91c8a41a2e69ed973fed53c3069d5003c99ee5d3df7376611",  # manuals
    (
        "test",
        "train",
        153,
    ): "4c487e153e3a26bfd834666b6e2e60ace0a76f52bbb30e80ba5a09eeb1af22c0",  # laws_and_regulations
    (
        "test",
        "train",
        158,
    ): "e9cbef369f97af4958ea7d7cf7f65dc03a9ddac9d5744893e4a50883a32a3b68",  # patents
    (
        "test",
        "train",
        168,
    ): "4716660effa825ae78ee29fe29afe10c0227b064edb02756d461a4705f1a7942",  # financial_reports
    (
        "test",
        "train",
        172,
    ): "3253c68c3b417d72b6aade780f222ad1ea6bf3360d876aec94e86aa199624451",  # scientific_articles
    (
        "test",
        "train",
        177,
    ): "da279d55eb8dad2e0921f4131a279be7850241e2fdb588fe83a5e09a41b45138",  # patents
    (
        "test",
        "train",
        184,
    ): "7980d48b383b3417af0145d95666db1440fc33085fd94afa5408ae08739e313c",  # patents
    (
        "test",
        "train",
        190,
    ): "48fd7ffc30c6af6feed358978cdb38c2fcb16ca7b9a54ea8c9ba9c1ff528cc5f",  # patents
    (
        "test",
        "train",
        191,
    ): "db396340efa94810a42eadab5fa66b7ffcbda144b5fe68fb3361895acd68b915",  # laws_and_regulations
    (
        "test",
        "train",
        201,
    ): "e3f101f1a03185a5682fd5cea200f29b132dfd8ae29262e10c0d9a91cb66a055",  # scientific_articles
    (
        "test",
        "train",
        215,
    ): "b1f11d70c8bc7d7d5e16f23b71a8fb65e9349e29a0e61d298687d897f633a092",  # financial_reports
    (
        "test",
        "train",
        230,
    ): "0bfb9b07b6a7e88a98d8cba8f6b70953e93e1d1a4295acf2cd898b2da9581794",  # patents
    (
        "test",
        "train",
        241,
    ): "cf39b3dbd6b50b8519bb292c5c8db238f04d53e797e2655fb3605ba0b84f47a5",  # laws_and_regulations
    (
        "test",
        "train",
        245,
    ): "43197f65b8adec5dfa0031593f8262e068cbd107a05a11799756cc610a34c0fb",  # manuals
    (
        "test",
        "train",
        249,
    ): "caf671bc711205943f5dfe863d141366e6ec340891d19228610d772709e68c3e",  # laws_and_regulations
}
SCREENSPOT_IMAGES = {  # (split, path in the zip) -> SHA-256 of the PNG
    (
        "calibration",
        "screenspotv2_image/mobile_0ze76a.png",
    ): "34f98aa071b80d87dd470cecf0e9edba2a1fb44c2219ec253ec41c66810b841a",
    (
        "calibration",
        "screenspotv2_image/mobile_fgypk7.png",
    ): "c0e891087a9773bc868c59595b55caa8920eee1ed1331be9117bec3bcc590c1f",
    (
        "calibration",
        "screenspotv2_image/web_94a52247-8dd4-4f19-82ea-19185a9b2649.png",
    ): "abc462bb1c88e4072cde3b60ec0e1c0e0d682a9f3d714500eed2c16812f9cc5d",
    (
        "calibration",
        "screenspotv2_image/web_68bcaf82-c297-4f24-af8e-77e4db9123ce.png",
    ): "e0f62a8f68b3e94aad8194d9f328ff1d4d6c8f1f670dd9811f0318b728ac5cf9",
    (
        "calibration",
        "screenspotv2_image/pc_d6b09201-c944-4ad9-a0a2-ff78e8f056ce.png",
    ): "94c81354e84bcbc2d9c631c5ad6f6b55420376f99cbc79442fbd8adeb31a2d17",
    (
        "calibration",
        "screenspotv2_image/pc_580035fc-f55e-4817-b0c5-b741fb034cd0.png",
    ): "55106d0234ddb38fa39de6e376629a1d26a29df47356998ed43a5eb6b5471ed7",
    (
        "test",
        "screenspotv2_image/mobile_8da8fbf4-c2b0-495f-88d3-9eb682c15ce7.png",
    ): "427923e422b581e0f939e9969bf70eb7174ebcccc635cce2203f7d013e946d2d",
    (
        "test",
        "screenspotv2_image/mobile_2b707da9-bf86-410d-b886-cba08b6efb35.png",
    ): "83a87021424f0407a83fde415e308a93fef7f2524b2abf2d9ea18ad797b8c513",
    (
        "test",
        "screenspotv2_image/mobile_51nu75.png",
    ): "984dc6e7b660c1743d8e6f1095478ac40a91b3c54f22a4d7ba73595c9c17736f",
    (
        "test",
        "screenspotv2_image/mobile_35047157-7939-4491-ab8d-4d1da41acc74.png",
    ): "35950f5e7b2b449081cdd95794cf756506fe793a73b3a70cf7a7e5365759451c",
    (
        "test",
        "screenspotv2_image/mobile_c9fe8f06-aa80-4f6a-abe2-5886567fdea3.png",
    ): "17b52672277874b1c4b140f22cd4c368643f6213b57ee749e4a530beb05a96a1",
    (
        "test",
        "screenspotv2_image/mobile_e9d69310-692c-4a78-8b8d-b961a5cfec70.png",
    ): "ba54e669dc3581019210784a462a6cbf1cec6a54a12c927c9d8c157fcc4af1f2",
    (
        "test",
        "screenspotv2_image/mobile_7d7609e2-696b-449e-a230-792dce8dd134.png",
    ): "73aeaa94a48459f6b05bc4169241de1d4786407f44a2cff1f370513cb067e352",
    (
        "test",
        "screenspotv2_image/mobile_c71efbd9-cd10-4564-949e-50b3b034328a.png",
    ): "3bf8bf2988ba7dd41a3225cfcc8988ab654229e04aaf7a7b335f81768ff48814",
    (
        "test",
        "screenspotv2_image/mobile_f45826c5-d796-46cf-b0c3-c4095206735c.png",
    ): "9b6f91ba9d72ef6f7076eb0e75c2b48668a25df569595ffa1ab6daf9668d320a",
    (
        "test",
        "screenspotv2_image/mobile_39d89f43-f1df-40b7-a0db-eef4bc2521d0.png",
    ): "6dd4c6ffd869f7d4ab587319f8280cdb136b0781ecf3e30addd45adfd2f9c846",
    (
        "test",
        "screenspotv2_image/web_586be1bf-6fab-43bf-adad-640eaab4a0df.png",
    ): "b59e22924d38110bede9a5de84f7472f507dad72d9f4914cd0effafd8927a55e",
    (
        "test",
        "screenspotv2_image/web_0c5f692d-4c32-4533-ac2a-d6f8d7c6d7c1.png",
    ): "a600ef1c8e2df50324925acd2ddc79c51c78297e3da1765a40c6a13571da74aa",
    (
        "test",
        "screenspotv2_image/web_cmyhc5.png",
    ): "eed25609255a547da2f29dae42a2c7e1e6abd97ae49910eff7ec34b064763e10",
    (
        "test",
        "screenspotv2_image/web_5d555c28-7e2a-4380-ad9e-4eeba9cc2383.png",
    ): "6f36034b1ee0f7f51041dbb12072c7bb48db709a8428945222c4f5e4b360cf69",
    (
        "test",
        "screenspotv2_image/web_c6e1ac03-ebaf-4ebe-8fb2-5d6f8769f385.png",
    ): "38d6f7941f044b6d3a9a262b5caf870a51b844f3878f7efaf6b82ae43ae52cae",
    (
        "test",
        "screenspotv2_image/web_48f086db-edfd-43d3-95b8-b2eee50367da.png",
    ): "e5961c0758dc3e396cc48bc14ea2c716854cd2ab1058f083d476c94e923a8830",
    (
        "test",
        "screenspotv2_image/web_7872daa1-5a12-4ada-95cc-0dd9e655fb4f.png",
    ): "47cc338ef5b8d7201973cce2dc99f856e09ced55a3d1b976b56edacccce6243c",
    (
        "test",
        "screenspotv2_image/web_626e849e-afe2-47c7-8e67-da7331497c25.png",
    ): "512512dc6c0c30cb22e57e1a6ff4deda84978daf29ad69b22a6d34b5ea8e0007",
    (
        "test",
        "screenspotv2_image/web_ab471260-bba4-4f1a-a34b-2391c3c88674.png",
    ): "d440b11ab892611fd8d10ada0865bba39bc73c3701237baa96ff5d7c866e1cb9",
    (
        "test",
        "screenspotv2_image/web_4af68da5-d7bb-4910-b434-1301097cda1f.png",
    ): "e7437fcff0af64cc8e688662889ff50def7a7428c5847e6f90568a99f9d3c345",
    (
        "test",
        "screenspotv2_image/pc_eb0b756c-e471-40eb-bfaa-06b432094ac6.png",
    ): "5b9e17ba299127e16e1929908eab50755997ae1f8491982ba740647d2047c1f4",
    (
        "test",
        "screenspotv2_image/pc_92e1062b-0d4a-4e14-8b25-b79e4b6c9b55.png",
    ): "267d1d875f5043340d30f0322d5a9e1beb18a419d938a197888f4a3ba11fc828",
    (
        "test",
        "screenspotv2_image/pc_155fc26b-cddb-4a03-b636-322a45c054e6.png",
    ): "16b776c773b7357b05758a74ea7a38c03d4e004bcb329d1aba1b758570d32eeb",
    (
        "test",
        "screenspotv2_image/pc_c69e46cd-d2a9-4dbf-8d0a-4532b750a691.png",
    ): "33de1bc6b560581f1918c804adfc0a9a406a0dacad9cf86e8f0dd95c150f0d95",
    (
        "test",
        "screenspotv2_image/pc_65c6ab58-5f56-4a53-a65d-5e88511bbe0f.png",
    ): "c672f3a2f43fb3f71388cfa3e9e122c522236ca85324d59f50a198aa1244bba6",
    (
        "test",
        "screenspotv2_image/pc_a2300b43-a1e0-4da9-aed4-3543b507d9a3.png",
    ): "4526f978acf9a96e694561d57211d0ece85af5d9506c5e5ce44037f345b68977",
    (
        "test",
        "screenspotv2_image/pc_58d89b93-10e2-41fe-8b6d-3532fd3bb832.png",
    ): "39813611f15ae130b2467ac15c5a9e6ef7285059ab58c8c7caced9c0b3feaf16",
    (
        "test",
        "screenspotv2_image/pc_b93bf9fd-afa5-40c0-b103-48f235f3ffe0.png",
    ): "9e21f97aaf86191865549854b0c0e56ace9b629541708e9b989e0af0139f5b69",
    (
        "test",
        "screenspotv2_image/pc_e618dc7e-8ffb-4a37-a317-9d3908c38395.png",
    ): "7b4a2e031ec38c4b664c4e9e4d5e582072787089b665988b97a4b706df4c08ee",
    (
        "test",
        "screenspotv2_image/pc_afcc8160-1ef9-4413-8d5e-b3aa88b2a879.png",
    ): "c7bf13588d6ab2a788c0b6dac5125b7f843ffd01b99817602f8e2c4bcf831920",
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check(data: bytes, digest: str, what: str) -> bytes:
    if _sha256(data) != digest:
        raise ValueError(f"{what}: SHA-256 mismatch with the recorded file, refusing to use it")
    return data


def _download(url: str, dst: Path, digest: str, download: bool) -> Path:
    """Download url to dst once (verified); later calls reuse dst after re-checking it."""
    if not dst.exists():
        if not download:
            raise FileNotFoundError(f"{dst} missing (run without --no-download)")
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as fh:
            while chunk := resp.read(1 << 20):
                fh.write(chunk)
        tmp.replace(dst)
    h = hashlib.sha256()
    with open(dst, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    if h.hexdigest() != digest:
        raise ValueError(f"{dst}: SHA-256 mismatch with the recorded file")
    return dst


class _HttpRange(io.RawIOBase):
    """Seekable read-only view of a remote file through HTTP range requests.

    Lets zipfile read ~30 members of the 1.3 GB ScreenSpot archive without downloading it.
    """

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, buf) -> int:
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        req = urllib.request.Request(
            self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"}
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)


def centre_crop(img: np.ndarray, max_side: int = MAX_SIDE) -> tuple[np.ndarray, int, int]:
    """Centre crop to at most max_side x max_side; returns (crop, x0, y0)."""
    h, w = img.shape[:2]
    ch, cw = min(h, max_side), min(w, max_side)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return img[y0 : y0 + ch, x0 : x0 + cw], x0, y0


def box_mask(shape: tuple[int, int], boxes: list[tuple[int, int, int, int, int]]) -> np.ndarray:
    """
    Input:  shape (H, W); boxes [(x0, y0, x1, y1, label)], painted in order (later wins),
            clipped to the image; x1/y1 exclusive.
    Output: uint8 (H, W) label map, BACKGROUND where no box covers a pixel.
    """
    mask = np.full(shape, BACKGROUND, np.uint8)
    h, w = shape
    for x0, y0, x1, y1, label in boxes:
        x0, x1 = max(0, int(x0)), min(w, int(np.ceil(x1)))
        y0, y1 = max(0, int(y0)), min(h, int(np.ceil(y1)))
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = label
    return mask


def _save(
    img: np.ndarray, mask: np.ndarray | None, out_dir: Path, category: str, split: str, name: str
) -> dict:
    path = out_dir / category / split / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path, optimize=True)
    row = {
        "path": path.as_posix(),
        "category": category,
        "split": split,
        "reference": "",
        "regions": "",
    }
    if mask is not None:
        mpath = out_dir / "regions" / category / f"{name}.png"
        mpath.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask).save(mpath, optimize=True)
        row["regions"] = mpath.as_posix()
    return row


def fetch_funsd(out_dir: Path, download: bool = True) -> list[dict]:
    """FUNSD scanned forms (category 'scan') with word-box text masks."""
    zpath = _download(FUNSD_URL, out_dir / "raw" / "funsd.zip", FUNSD_ZIP_SHA256, download)
    rows = []
    with zipfile.ZipFile(zpath) as zf:
        for (split, member), digest in FUNSD_IMAGES.items():
            blob = _check(zf.read(f"dataset/{member}"), digest, f"FUNSD {member}")
            img = np.asarray(Image.open(io.BytesIO(blob)))
            ann_name = member.replace("/images/", "/annotations/").replace(".png", ".json")
            form = json.loads(zf.read(f"dataset/{ann_name}"))["form"]
            boxes = [
                (*w["box"], TEXT) for entity in form for w in entity["words"] if w["text"].strip()
            ]
            mask = box_mask(
                img.shape[:2], [(x0, y0, x1 + 1, y1 + 1, lab) for x0, y0, x1, y1, lab in boxes]
            )
            rows.append(_save(img, mask, out_dir, "scan", split, Path(member).stem))
    return rows


def fetch_doclaynet(out_dir: Path, download: bool = True) -> list[dict]:
    """DocLayNet-small pages with a picture and text (category 'mixed_page'), layout masks."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("DocLayNet needs pyarrow: uv sync --extra realdata") from exc
    rows = []
    for psplit in ("validation", "test", "train"):
        wanted = {
            idx: (split, digest)
            for (split, ps, idx), digest in DOCLAYNET_PAGES.items()
            if ps == psplit
        }
        ppath = _download(
            DOCLAYNET_URL.format(split=psplit),
            out_dir / "raw" / f"doclaynet_{psplit}.parquet",
            DOCLAYNET_PARQUET_SHA256[psplit],
            download,
        )
        table = pq.read_table(ppath, columns=["image", "bboxes_block", "categories"])
        for idx, (split, digest) in sorted(wanted.items()):
            blob = _check(
                table.column("image")[idx].as_py()["bytes"], digest, f"DocLayNet {psplit}[{idx}]"
            )
            img = np.asarray(Image.open(io.BytesIO(blob)).convert("RGB"))
            cats = table.column("categories")[idx].as_py()
            bbs = table.column("bboxes_block")[idx].as_py()  # COCO [x, y, w, h] on the image grid
            # text first, pictures last: a caption drawn inside a figure belongs to the figure
            boxes = [
                (x, y, x + bw, y + bh, PICTURE if c == DOCLAYNET_PICTURE else TEXT)
                for (x, y, bw, bh), c in sorted(
                    zip(bbs, cats, strict=True), key=lambda t: t[1] == DOCLAYNET_PICTURE
                )
            ]
            mask = box_mask(img.shape[:2], boxes)
            img, mask = img[:MAX_SIDE, :MAX_SIDE], mask[:MAX_SIDE, :MAX_SIDE]
            rows.append(
                _save(img, mask, out_dir, "mixed_page", split, f"doclaynet_{psplit}_{idx:03d}")
            )
    return rows


def fetch_screenspot(out_dir: Path, download: bool = True) -> list[dict]:
    """ScreenSpot-v2 GUI screenshots (category 'screenshot'), centre-cropped, no masks."""
    rows, cache = [], out_dir / "raw" / "screenspot"
    archive = None
    for (split, member), digest in SCREENSPOT_IMAGES.items():
        local = cache / Path(member).name
        if not local.exists():
            if not download:
                raise FileNotFoundError(f"{local} missing (run without --no-download)")
            if archive is None:
                archive = zipfile.ZipFile(
                    io.BufferedReader(_HttpRange(SCREENSPOT_URL), buffer_size=1 << 20)
                )
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(_check(archive.read(member), digest, f"ScreenSpot {member}"))
        blob = _check(local.read_bytes(), digest, f"ScreenSpot {member}")
        with Image.open(io.BytesIO(blob)) as im:
            rgba = im.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img, _, _ = centre_crop(np.asarray(Image.alpha_composite(white, rgba).convert("RGB")))
        rows.append(_save(img, None, out_dir, "screenshot", split, Path(member).stem))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="real_datasets", description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=Path("data/real"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest_real.csv"))
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args(argv)
    download = not args.no_download
    rows = fetch_funsd(args.out_dir, download)
    rows += fetch_doclaynet(args.out_dir, download)
    rows += fetch_screenspot(args.out_dir, download)
    write_manifest(rows, args.manifest, MANIFEST_REAL_COLUMNS)
    counts: dict[tuple[str, str], int] = {}
    for r in rows:
        counts[r["category"], r["split"]] = counts.get((r["category"], r["split"]), 0) + 1
    for (category, split), n in sorted(counts.items()):
        print(f"{category:12s} {split:12s} {n}")
    print(f"wrote {args.manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
