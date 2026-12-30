"""harder_make.py PYARROW_DIR -> data/harder.json (questions) + data/harder_tests.json (contest tests) from data/lcb/test6.jsonl and data/mmlu_pro/test.parquet.
Datasets on Hugging Face: livecodebench/code_generation_lite and TIGER-Lab/MMLU-Pro. Run it from the repo folder."""
import base64,io,json,pickle,random,sys,zlib; sys.path.append(sys.argv[1]); import pyarrow.parquet as pq
class Safe(pickle.Unpickler):   # the tests are pickled strings; anything else is refused
    def find_class(self,*a): raise pickle.UnpicklingError(a)
rnd=random.Random(7); out=[]; tests={}
L=[json.loads(l) for l in open("data/lcb/test6.jsonl",encoding="utf8")]
for lv,n in(("easy",30),("medium",52),("hard",18)):
    for x in rnd.sample([y for y in L if y["difficulty"]==lv],n):
        try: pv=json.loads(x["private_test_cases"])
        except ValueError: pv=json.loads(Safe(io.BytesIO(zlib.decompress(base64.b64decode(x["private_test_cases"])))).load())
        t=json.loads(x["public_test_cases"])+pv; i="lcb/"+x["question_id"]; out.append(dict(id=i,kind="lcb",level=lv,question=x["question_content"],starter=x["starter_code"]))
        tests[i]=dict(func=json.loads(x["metadata"] or "{}").get("func_name"),tests=[dict(input=y["input"],output=y["output"]) for y in t])
M=pq.read_table("data/mmlu_pro/test.parquet").to_pylist()
for c in sorted({x["category"] for x in M}):
    for x in rnd.sample([y for y in M if y["category"]==c],10): out.append(dict(id=f"mmlu/{x['question_id']}",kind="mmlu",level=c,question=x["question"],options=list(x["options"]),answer=x["answer"]))
rnd.shuffle(out); json.dump(out,open("data/harder.json","w",encoding="utf8")); json.dump(tests,open("data/harder_tests.json","w",encoding="utf8"))
print(len(out),"questions, longest",max(len(x["question"]) for x in out),"chars; tests per problem",min(len(v["tests"]) for v in tests.values()),"to",max(len(v["tests"]) for v in tests.values()))
