from score3 import keys, read, load, regression, parent_file, compare, diff

if __name__ == "__main__":
    for name, key in keys.items():
        if name == "hold":
            continue
        labs = read(key)
        if name == "confirm":
            labs = [
                dict(x, group=x["id"], family="independent", decline=[-1]) for x in labs
            ]
        base = load(labs, parent_file(name))
        m = compare(base, base) if name == "challenge" else diff(base, base)
        assert not regression({name: m})
        m[next(iter(m))]["score"][2] = -0.01
        assert regression({name: m})
        print("guard tests passed", name)
