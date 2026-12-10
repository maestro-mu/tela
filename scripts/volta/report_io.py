import json


def write_rows(path,value,arrays=()):
    header={key:item for key,item in value.items() if key not in arrays}
    text=json.dumps(header,indent=2,ensure_ascii=False,allow_nan=False).rstrip()[:-1].rstrip()
    separator="," if header else ""
    for key in arrays:
        if key not in value:continue
        rows=",\n".join("    "+json.dumps(row,ensure_ascii=False,separators=(",",":"),allow_nan=False) for row in value[key])
        text+=separator+"\n  "+json.dumps(key)+": [\n"+rows+"\n  ]"
        separator=","
    path.write_text(text+"\n}\n")
