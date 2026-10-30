#!/bin/bash
cd ~/v2d_exp
for ep in "$@"; do
  docker run --rm --gpus all --shm-size 8g --user $(id -u):$(id -g) -e HOME=/tmp -v $PWD/GVHMR:/gvhmr -v $PWD/scripts:/scripts -v $PWD/t1val:/t1val --entrypoint python v2d_gvhmr /scripts/gvhmr_run.py /t1val/videos/episode_$(printf %06d $ep).mp4 /t1val/gvhmr_out /t1val/videos/val_intrinsics.json $ep > t1val/gvhmr_out/log_ep$ep.txt 2>&1
  echo "ep $ep exit $? $(grep -c "saved joints" t1val/gvhmr_out/log_ep$ep.txt)"
done
echo BATCH_DONE
