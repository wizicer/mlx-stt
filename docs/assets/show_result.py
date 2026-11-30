import json
import sys

data = json.load(open(sys.argv[1]))
print(data["text"])
print("tokens:", len(data["segments"][0]["tokens"]))
print(data["segments"][0]["tokens"][:5])
