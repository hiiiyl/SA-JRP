def service_levels(tape,row):
    end=tape.d.steps-30
    eligible=sum(len(batch) for tick,batch in enumerate(tape.arrivals) if tick<=end)
    ontime=sum(release<=end and finish-release<=30 for finish,release,_,_ in row["finishes"])
    return eligible,ontime
