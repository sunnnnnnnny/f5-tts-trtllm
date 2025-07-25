

# conver model 
scripts/convert.sh



# server
ln -s vocoder.plan ./model_repo/vocoder/1/vocoder.plan
tritonserver --model-repository=/models/F5/model_repo


# client 
run.sh


