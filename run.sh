echo "Testing http client"
audio=../../infer/examples/basic/basic_ref_en.wav
reference_text="Some call me nature, others call me mother nature."
target_text="I don't really care what you call me. I've been a silent spectator, watching species evolve, empires rise and fall. But always remember, I am mighty and enduring."

audio=baidu_4100_1-2.wav

reference_text="七速双离合变速器不仅平顺，还提升了燃油经济性。"
# target_text="车身侧面线条舒展，隐藏式门把手和车顶行李架的加入，增添了整车的运动感。"

#python3 client_http.py --reference-audio $audio --reference-text "$reference_text" --target-text "$target_text" # --speed 1.0

python3 client_http_old.py --target-text "$target_text" --speed 1.0



