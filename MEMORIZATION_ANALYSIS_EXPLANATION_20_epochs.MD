# Notes about this document
To supplement the analysis on the transfer of a model between PHAIR and DALY-CARE, we also trained a model for 20 epochs instead of 10. This produced qualititvely the same findings with regards to memorization, so we mostly defer to the previous report for specific details to avoid repetition. Note that this report pertains to exactly the same intention and model type. 

In sum, all the same conclusions that pertained to the last model also pertain to this instantiation. 
We performed all the same analyses, where the primary check again was passed. 
In the supplementary checks, we did a manual review of some of the flagged cases that persisted after diversity filtering was enabled. These were cases where the model had excess performance in training compared to test. 
The manual review revealed that mostly this *was* also low diversity behavior but with more unique tokens. Patterns were typically a recurring medical event which gives both the contact information regarding the specialty, region, etc - as well as the actual underlying event. The model could then repeat those sequences, presumably because it learned that these events were monitored afterwards. 

None of the other checks warranted further attention, and we defer to the previous report for the overall reason for the checks and their conclusions. 