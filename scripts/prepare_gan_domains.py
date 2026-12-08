from pathlib import Path

root = Path.home() / "shared_data"

source = root / "processed/night_wildlife/serengeti/pool"
target = root / "gan_datasets/serengeti_v1"

mapping = {
    "trainA": ("train_day", 4881),
    "trainB": ("train_night", 3748),
}

for domain, (pool, expected) in mapping.items():
    src = source / pool / "images"
    dst = target / domain

    files = sorted(
        p for p in src.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    assert len(files) == expected, (domain, len(files))
    assert len({p.name for p in files}) == len(files)

    dst.mkdir(parents=True, exist_ok=True)

    for p in files:
        link = dst / p.name

        if link.is_symlink():
            assert link.resolve() == p.resolve()
        elif link.exists():
            raise RuntimeError(f"File conflict: {link}")
        else:
            link.symlink_to(p.resolve())

    print(domain, ":", len(files), "images linked")

print("GAN dataset:", target)
