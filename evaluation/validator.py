import json, re, sys
from collections import Counter, defaultdict

REQUIRED_KEYS = {"name","email","phone","location","links","current_title",
                  "skills","experience","education","certifications","languages"}
LINK_KEYS = {"linkedin","github","portfolio"}
EXP_KEYS = {"company","title","start_date","end_date","description"}
EDU_KEYS = {"institution","degree","field","start_date","end_date"}
DATE_RE = re.compile(r"^\d{4}(-\d{2})?$|^present$", re.IGNORECASE)

def norm(s):
    return re.sub(r"\s+", " ", s).strip().lower() if isinstance(s, str) else s

def grounded(value, input_text):
    """Check if a string value is a verbatim substring of input (whitespace-normalized)."""
    if value is None:
        return True
    return norm(value) in norm(input_text)

def check_example(ex, idx, input_text):
    issues = []
    out = ex.get("output")
    if not isinstance(out, dict):
        return [f"[{idx}] output is not a dict"]

    missing = REQUIRED_KEYS - out.keys()
    extra = out.keys() - REQUIRED_KEYS
    if missing: issues.append(f"[{idx}] missing keys: {missing}")
    if extra: issues.append(f"[{idx}] unexpected keys: {extra}")

    # scalar null checks
    for k in ["name","email","phone","location","current_title"]:
        v = out.get(k)
        if v is not None and not isinstance(v, str):
            issues.append(f"[{idx}] {k} should be string or null, got {type(v).__name__}")
        if isinstance(v, str) and v.strip() == "":
            issues.append(f"[{idx}] {k} is empty string '' — should be null instead")
        if not grounded(v, input_text):
            issues.append(f"[{idx}] {k}='{v}' NOT verbatim-grounded in input")

    # links
    links = out.get("links")
    if not isinstance(links, dict):
        issues.append(f"[{idx}] links should be an object")
    else:
        if links.keys() - LINK_KEYS or LINK_KEYS - links.keys():
            issues.append(f"[{idx}] links keys malformed: {links.keys()}")
        for k, v in links.items():
            if isinstance(v, str) and v.strip() == "":
                issues.append(f"[{idx}] links.{k} is empty string — should be null")
            if not grounded(v, input_text):
                issues.append(f"[{idx}] links.{k}='{v}' NOT verbatim-grounded")

    # list fields
    for k in ["skills","certifications","languages"]:
        v = out.get(k)
        if not isinstance(v, list):
            issues.append(f"[{idx}] {k} should be a list, got {type(v).__name__}")
        else:
            for item in v:
                if not grounded(item, input_text):
                    issues.append(f"[{idx}] {k} item '{item}' NOT verbatim-grounded")

    # experience
    exp = out.get("experience")
    if not isinstance(exp, list):
        issues.append(f"[{idx}] experience should be a list")
    else:
        for j, e in enumerate(exp):
            if not isinstance(e, dict):
                issues.append(f"[{idx}] experience[{j}] not an object"); continue
            if e.keys() - EXP_KEYS or EXP_KEYS - e.keys():
                issues.append(f"[{idx}] experience[{j}] keys malformed: {e.keys()}")
            for k in ["company","title","description"]:
                if not grounded(e.get(k), input_text):
                    issues.append(f"[{idx}] experience[{j}].{k}='{e.get(k)}' NOT grounded")
            for k in ["start_date","end_date"]:
                v = e.get(k)
                if v is not None and not DATE_RE.match(str(v)):
                    issues.append(f"[{idx}] experience[{j}].{k}='{v}' bad date format")

    # education
    edu = out.get("education")
    if not isinstance(edu, list):
        issues.append(f"[{idx}] education should be a list")
    else:
        for j, e in enumerate(edu):
            if not isinstance(e, dict):
                issues.append(f"[{idx}] education[{j}] not an object"); continue
            if e.keys() - EDU_KEYS or EDU_KEYS - e.keys():
                issues.append(f"[{idx}] education[{j}] keys malformed: {e.keys()}")
            for k in ["institution","degree","field"]:
                if not grounded(e.get(k), input_text):
                    issues.append(f"[{idx}] education[{j}].{k}='{e.get(k)}' NOT grounded")
            for k in ["start_date","end_date"]:
                v = e.get(k)
                if v is not None and not DATE_RE.match(str(v)):
                    issues.append(f"[{idx}] education[{j}].{k}='{v}' bad date format")

    return issues

def main(path):
    all_issues = []
    stats = Counter()
    instructions = Counter()
    input_lengths = []
    names_seen, emails_seen, phones_seen = set(), set(), set()
    dup_identity = []

    with open(path) as f:
        lines = [l for l in f if l.strip()]

    print(f"Total examples: {len(lines)}\n")

    for idx, line in enumerate(lines, 1):
        try:
            ex = json.loads(line)
        except json.JSONDecodeError as e:
            all_issues.append(f"[{idx}] INVALID JSON: {e}")
            continue

        for k in ["instruction","input","output"]:
            if k not in ex:
                all_issues.append(f"[{idx}] missing top-level key '{k}'")

        input_text = ex.get("input","")
        input_lengths.append(len(input_text.split()))
        instructions[ex.get("instruction","")] += 1

        out = ex.get("output", {})
        if isinstance(out, dict):
            name, email, phone = out.get("name"), out.get("email"), out.get("phone")
            if name:
                if name in names_seen: dup_identity.append(f"[{idx}] duplicate name: {name}")
                names_seen.add(name)
            if email:
                if email in emails_seen: dup_identity.append(f"[{idx}] duplicate email: {email}")
                emails_seen.add(email)
            if phone:
                if phone in phones_seen: dup_identity.append(f"[{idx}] duplicate phone: {phone}")
                phones_seen.add(phone)

            stats["email_null"] += out.get("email") is None
            stats["phone_null"] += out.get("phone") is None
            stats["location_null"] += out.get("location") is None
            stats["current_title_null"] += out.get("current_title") is None
            stats["no_certifications"] += out.get("certifications") == []
            stats["has_present_role"] += any(
                isinstance(e, dict) and e.get("end_date") == "present"
                for e in out.get("experience", []) if isinstance(out.get("experience"), list)
            )

        all_issues.extend(check_example(ex, idx, input_text))

    print("=== STRUCTURAL / GROUNDEDNESS ISSUES ===")
    if not all_issues:
        print("None found ✅")
    else:
        for issue in all_issues:
            print(issue)
    print(f"\nTotal issues: {len(all_issues)}")

    print("\n=== DUPLICATE IDENTITY CHECK ===")
    if not dup_identity:
        print("None found ✅")
    else:
        for d in dup_identity:
            print(d)

    print("\n=== INSTRUCTION PARAPHRASE DISTRIBUTION ===")
    for instr, count in instructions.most_common():
        print(f"  {count:3d}x  {instr[:70]}")

    print("\n=== COVERAGE STATS (out of {}) ===".format(len(lines)))
    for k, v in stats.items():
        print(f"  {k}: {v}")

    print("\n=== INPUT LENGTH (words) ===")
    if input_lengths:
        print(f"  min={min(input_lengths)}  max={max(input_lengths)}  avg={sum(input_lengths)/len(input_lengths):.0f}")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/mnt/user-data/uploads/resumes.jsonl")
