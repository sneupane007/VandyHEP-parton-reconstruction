g++ main214_sample.cc -o generate $(/home/neupas2/Documents/VandyHEP-parton-reconstruction/pythia8316/bin/pythia8-config --cxxflags --ldflags)
# Build on macOS against the local Pythia 8.317:
g++ main214.cc -o generate $(/Users/sujalneupane/Documents/undergrad_research/pythia8317/bin/pythia8-config --cxxflags --ldflags)
# Build against Pythia 8.315 from CERN LCG_108 on cvmfs (ACCRE): comment out the line above, uncomment these two.
# source /cvmfs/sft.cern.ch/lcg/views/LCG_108/x86_64-el9-gcc13-opt/setup.sh
# g++ -O2 main214.cc -o generate $(pythia8-config --cxxflags --ldflags)
# Run: ./generate [nEvent] [seed] [outPrefix]
