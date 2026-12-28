from app import app
import io,pymupdf
client=app.test_client()
for question,mode in [('What is MPI?','answer'),('Make short notes','notes'),('Quiz me','quiz'),('Prepare me for my exam in 3 days','exam')]:
    r=client.post('/study',data={'q':question})
    print(question,r.status_code,r.json and r.json['tool'],r.json and r.json.get('answer'),flush=True)
    assert r.json['tool']==mode
    if mode=='exam':assert len(r.json['plan'])==3 and len(r.json['quiz'])==3 and r.json['notes']
pdf=pymupdf.open()
pdf.new_page().insert_text((40,70),'The capital city of France is Paris.')
r=client.post('/study',data={'q':'What is the capital of France?','mode':'answer','file':(io.BytesIO(pdf.tobytes()),'demo.pdf')})
print(r.json)
assert r.json['sources'][0][0]=='Page 1'
assert client.post('/study',data={'mode':'answer','q':'zxyabc'}).json['sources']==[]
