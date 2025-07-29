

# conver model 
scripts/convert.sh


# server
```
ln -s /models/F5/model_repo/vocoder/1/vocoder.plan ./model_repo/vocoder/1/vocoder.plan  
tritonserver --model-repository=/models/F5/model_repo
```

# client 
python3 client/http_client.py


