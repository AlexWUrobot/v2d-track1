#!/usr/bin/env bash
# Wait for PC2's /data/v2d_track3 and the flash_chord image, copy motion data, run a speed smoke test.
PC2=wendy@192.168.0.160
until ssh $PC2 'test -w /data/v2d_track3'; do sleep 20; done; echo "$(date +%T) /data ready"
until grep -q "^exit" logs/pc2_image_copy.log; do sleep 20; done; echo "$(date +%T) image copy: $(tail -2 logs/pc2_image_copy.log | tr '\n' ' ')"
ssh $PC2 'mkdir -p /data/v2d_track3/{motion,outputs,results,logs} && cd ~/Documents/GitHub/v2d_track3 && for d in motion outputs results logs; do ln -sfn /data/v2d_track3/$d $d; done'
rsync -a /data/v2d_track3/motion/{merged,processed,reconstructed_stage} $PC2:/data/v2d_track3/motion/ && echo "$(date +%T) motion copied"
ssh $PC2 'cd ~/Documents/GitHub/v2d_track3 && scripts/train_episode.sh evaluation 5 smoke training.total_environment_steps=2048000 training.checkpoint.save_interval_environment_steps=2048000 && docker wait t3_evaluation_005_smoke; grep -E "training progress|completed|rror" /data/v2d_track3/outputs/evaluation_005_smoke/train.log | tail -3'
echo "$(date +%T) setup done"
