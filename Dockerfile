FROM pklehre/ec2025-lab2

ADD maxsat.py /bin

CMD ["-username", "pxi357", "-submission", "python3 /bin/maxsat.py"]
