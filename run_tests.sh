#!/bin/bash

#PBS -N test_CLAMP
#PBS -l select=1:ncpus=1:mem=16gb:ompthreads=1:mpiprocs=1
#PBS -l walltime=06:00:00
#PBS -j oe
source ~/.bashrc
conda activate gcpy
cd /rds/general/user/seastham/home/python/fallstreak
#cd $PBS_JOBDIR
#python3 -u lowmem_performance.py test_only 2>&1 | tee log.CLAMP
#python3 -u lowmem_performance.py 2>&1 | tee log.CLAMP
echo $( date ) > log.CLAMP
for test_type in meteorology convergence; do
    for i_opt in $( seq 1 12 ); do
        python3 -u multi_test.py '.' $test_type $i_opt 2>&1 | tee -a log.CLAMP 
        if [[ $? -ne 0 ]]; then
            echo "Simulation failed!"
            exit 101
        fi
    done
done
