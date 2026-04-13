FROM pklehre/ec2025-lab2

ADD pxi357.py /bin

CMD ["-username", "pxi357", "-submission", "python3 /bin/pxi357.py"]
