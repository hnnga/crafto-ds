"""Vietnamese display labels. Keep operator and detector IDs unchanged in reports."""

OPERATORS = {
    "hand_edit": "sửa bàn tay",
    "image_edit": "chỉnh sửa ảnh",
    "accessory_restore": "khôi phục phụ kiện",
}

EDITORS = {
    "qwen": "Qwen Image Edit",
    "klein": "FLUX.2 Klein 4B",
    "klein_ref": "FLUX.2 Klein 4B với ảnh gốc",
    "klein_masked_ref": "FLUX.2 Klein 4B (ảnh tham chiếu có mặt nạ)",
}

ACCESSORIES = {
    "watch": "đồng hồ",
    "ring": "nhẫn",
    "bracelet": "vòng tay",
    "necklace": "dây chuyền",
}


def accessory_names(labels):
    return ", ".join(ACCESSORIES.get(label, label) for label in labels)
