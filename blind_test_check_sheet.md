# Blind test: check sheet

For each question: does the passage support the expected answer, and is the verdict on the system's answer fair? Mark it `ok` or `no`.

The first part holds every text answer marked wrong; the second, 20 random answers marked correct.

## Marked wrong

### t-015: What is the property disposition fee limit as a percentage of the sales price for Realmark Property Investors V, in its 1999 10-K?

- **Expected:** 2.75% of the sales price (or 50% of customary charges, if less).
- **System said:** The property disposition fee limit is 3% of the sales price [704165_2012.htm::chunk000042].
- **Why marked wrong:** another partnership's filing, from 2012
- **Your check:** 

> … are also allowed to collect a property disposition fee upon sale of acquired properties. This fee is not to exceed the lesser of 50% of amounts customarily charged in arm's-length transactions by others rendering similar services for comparable properties or 2.75% of the sales price. The property disposition fee is subordinate to payments to the Limited Partners of a cumulative annual return (not compounded) equal to 7% of their average adjusted capital balan… (`790067_1999.txt::chunk000019`)

### t-026: How much did Harvest Natural Resources expect to spend in 1997 on the Delta Centro seismic survey, according to its 1996 10-K?

- **Expected:** Approximately $6-7 million.
- **System said:** According to the 1995 document, Harvest Natural Resources expected to spend approximately $6-7 million on the Delta Centro seismic survey in total, with $2 million expected to be spent in 1996 and the remainder in 1997 [845289_1995.txt::chunk000017].
- **Why marked wrong:** used the 1995 filing, which gives a different 1997 cost; the pattern matched the total
- **Your check:** 

> …cant experience in seismic and drilling operations. DRILLING AND DEVELOPMENT ACTIVITY The venture has commenced a 3-D seismic survey over the southwestern portion of the Delta Centro Block at an expected total cost to the Company during 1997 of approximately $6-7 million. Following the initial interpretation of the seismic data, the venture intends to drill an initial exploration well during 1998, at a cost to the Company of approximately $4 million. Subseque… (`845289_1996.txt::chunk000014`)

### t-031: How large a dividend did Calavo pay in fiscal 2017?

- **Expected:** $15.7 million.
- **System said:** Calavo paid a cash dividend totaling $16.7 million in fiscal 2017 [1133470_2017.htm::chunk000044][1133470_2017.htm::chunk000142][1133470_2017.htm::chunk000036].
- **Why marked wrong:** gives the dividend paid in December 2017, which is fiscal 2018
- **Your check:** 

> …es additional investment in FreshRealm of $9.1 million, and additional investment in Agricola Don Memo of $0.5 million, partially offset by proceeds received from the repayment of the loans to San Rafael of $0.4 million. Cash used in financing activities was $15.7 million, $33.6 million and $15.8 million for fiscal years 2017, 2016 and 2015. Cash used during fiscal year 2017 primarily related to receipts on our credit facilities totaling $1.0 million, partiall… (`1133470_2017.htm::chunk000076`)

### t-047: How much did sales grow in Flowserve's Flow Control Division in 2011?

- **Expected:** $275.8 million, or 23.0%.
- **System said:** Based on the supplied context, Flowserve's Flow Control Division (FCD) sales in 2011 increased by **$478.2 million**, or **11.9%**, as compared with 2010 [30625_2011.htm::chunk000054]. This increase included currency benefits of approximately $144 million and was primarily due to FCD, which had increased original equipment sales [30625_2011.htm::chunk000054].
- **Why marked wrong:** gives the whole company, not the division
- **Your check:** 

> …elays in the chemical and oil and gas industries. Of the $1.3 billion of bookings in 2010, approximately 27% were from oil and gas, 27% from chemical, 26% from general industries 18% from power generation and 2% from water management. Sales in 2011 increased $275.8 million, or 23.0%, as compared with 2010. The increase included currency benefits of approximately $48 million. Customer sales increased by approximately $172 million (including currency benefits of … (`30625_2011.htm::chunk000081`)

### t-061: Which markets were USA Video's hardware customers mainly in, according to its 2000 10-K?

- **Expected:** Entertainment and education.
- **System said:** According to the supplied context, USA Video's principal market was the business-to-business sector rather than the individual consumer sector [1107280_2002.txt::chunk000012]. The company designed and marketed systems to business customers [1107280_2000.txt::chunk000000]. Additionally, it anticipated conducting licensing negotiations with companies providing VOD-enabling hardware, including consumer hardware such as digital video recording device
- **Why marked wrong:** describes the general market, partly from the 2002 filing
- **Your check:** 

> … complete StreamHQ(TM) systems (hardware and software), may be made if customers desire to actually own and operate their own systems. Customers and Markets To date, USA Video's sales of end-to-end hardware systems have been made primarily to customers in the entertainment and education markets. As the Company transitions to a services-based model, it expects to target additional major industry markets. USA Video believes businesses requiring some or all of the followi… (`1107280_2000.txt::chunk000015`)

### t-079: How much could Service Corporation International still borrow under its credit facilities at the end of 1997?

- **Expected:** Approximately $530 million.
- **System said:** At December 31, 1997, Service Corporation International had approximately $530,000 of available borrowings under various revolving credit facilities and lines of credit [89089_1997.txt::chunk000028]. The Company's primary revolving credit agreement provides for borrowings up to $1,000,000 [89089_1997.txt::chunk000051]. Additionally, the Company has various revolving credit facilities and lines of credit which currently provide for aggregate borro
- **Why marked wrong:** says $530,000; the filing reports in thousands, so it is $530 million
- **Your check:** 

> …any expects adequate sources of funds to be available to finance its future operations and acquisitions through internally generated funds, borrowings under credit facilities and the issuance of securities. At December 31, 1997, the Company had approximately $530,000 of available borrowings under various revolving credit facilities and lines of credit. At December 31, 1997, the Company had the ability to issue $550,000 in securities registered with the Commis… (`89089_1997.txt::chunk000028`)

## Marked correct (random 20)

### t-029: How many students received special education services in 2018-19, according to Cross Country Healthcare's 2020 10-K?

- **Expected:** 7.1 million (14% of public school students).
- **System said:** According to the U.S. Department of Education report cited in Cross Country Healthcare's 2020 10-K, 7.1 million students ages 3-21 received special education services under the Individuals with Disabilities Education Act (IDEA) in 2018-19 [1141103_2020.htm::chunk000022].
- **Your check:** 

> …Education, National Center for Education Statistic Report titled “The Condition of Education" (May 19, 2020), in 2018-19, the number of students ages 3-21 who received special education services under the Individuals with Disabilities Education Act (IDEA) was 7.1 million, or 14% of all public school students. The IDEA requires that these children and young adults receive care from speech language pathologists, physical therapists, occupational therapists, nurses and … (`1141103_2020.htm::chunk000022`)

### t-011: What product does Lumiox plan to sell first, according to its 2015 10-K?

- **Expected:** LED flood lights (for the playground sector).
- **System said:** According to the 2015 10-K, Lumiox plans to sell LED flood lights complete with metal housing targeting the playground sector first. [1631001_2015.htm::chunk000005]
- **Your check:** 

> …, no revenue, limited financial backing and limited assets. Our plan is to operate an online store of Light Emitting Diode (LED) Lighting Products initially selling LED flood lights complete with metal housing targeting the playground sector. Once we have completed our current offering we will design and develop our website. We expect to complete the design and development of ou… (`1631001_2015.htm::chunk000005`)

### t-052: Why did Rofin-Sinar take a $1.4 million special charge in fiscal 1997?

- **Expected:** To settle a customer dispute over use of an existing product in a newly developed application.
- **System said:** Rofin-Sinar took a $1.4 million special charge in fiscal 1997 because it related to the settlement of a customer dispute arising out of the use of one of the Company's existing products in a newly developed customer application [1019361_1997.txt::chunk000060].
- **Your check:** 

> …t expenses remained unchanged at 8%. Current year research and development spending includes a $1.7 million outlay towards the Company's diode-pumped solid-state laser program. Special Charge - The special charge of $1.4 million relates to the settlement of a customer dispute arising out of the use of one of the Company's existing products in a newly developed customer application. Income from Operations - The Company's income from operations of $13.2 million for … (`1019361_1997.txt::chunk000060`)

### t-010: How much did Hallmark Financial hold in cash and investments, excluding restricted amounts, at the end of 2008?

- **Expected:** $352.7 million.
- **System said:** Hallmark Financial held $352.7 million in cash and investments, excluding restricted amounts, at the end of 2008 [819913_2008.htm::chunk000089].
- **Your check:** 

> …ntage for the years ended December 31, 2008 and 2007 was 170% and 181%, respectively. Comparison of December 31, 2008 to December 31, 2007 On a consolidated basis, our cash and investments, excluding restricted cash and investments, at December 31, 2008 were $352.7 million compared to $411.7 million at December 31, 2007. Settlement of receivables and payables for securities during the first quarter of 2008, as well as a decline in market value for the period, c… (`819913_2008.htm::chunk000089`)

### t-050: What annual retainer did GMAC pay each non-employee director in 2009?

- **Expected:** $180,000.
- **System said:** In 2009, GMAC paid each non-employee director an annual retainer of $180,000 [40729_2009.htm::chunk000566].
- **Your check:** 

> …MAC retirement plan. 2009 Director Compensation Employee directors do not receive any separate compensation for their Board activities. Non-employee directors receive the compensation described below. Each non-employee director receives an annual retainer of $180,000. In addition to the annual retainer, non-employee directors who serve as a chair of a standing committee receives a retainer for such service in the amount of $45,000 for the chair of the Audit Commi… (`40729_2009.htm::chunk000566`)

### t-070: How much were Amicus Therapeutics' restructuring charges in 2009, according to its 2010 10-K?

- **Expected:** $1.5 million.
- **System said:** According to its 2010 10-K, Amicus Therapeutics' restructuring charges in 2009 were $1.5 million [1178879_2010.htm::chunk000024]. This total included $0.9 million for employment termination costs and a facilities consolidation charge of $0.6 million [1178879_2010.htm::chunk000024]. The restructuring charges were recorded in the fourth quarter of 2009 due to a corporate restructuring implemented that same quarter [1178879_2010.htm::chunk000024].
- **Your check:** 

> …were $1.5 million in 2009 due to the corporate restructuring implemented in the fourth quarter of 2009. This measure was intended to reduce costs and to align the Company’s resources with its key strategic priorities.… (`1178879_2010.htm::chunk000028`)

### t-046: How much did Colgate-Palmolive have in foreign exchange contracts to buy foreign currencies at the end of 1994?

- **Expected:** Approximately $390.7 million.
- **System said:** Colgate-Palmolive had approximately $390.7 million in foreign exchange contracts to buy foreign currencies at the end of 1994 [21665_1994.txt::chunk000064][21665_1994.txt::chunk000028].
- **Your check:** 

> …s financial position. The terms of these contracts are rarely longer than three years. As of December 31, 1994 and 1993, the Company had approximately $390.7 and $439.0, respectively, of outstanding foreign exchange contracts in which foreign currencies were purchased, and approximately $6.9 in which foreign currencies were sold as of December 31, 1994. A… (`21665_1994.txt::chunk000064`)

### t-049: How many Avatar shares were given to acquire the Hilcoast executives and systems in 1997?

- **Expected:** 75,000 shares.
- **System said:** Avatar gave 75,000 shares of common stock to acquire key executives, systems, and software from Hilcoast Development Corp. on October 3, 1997 [39677_1997.txt::chunk000054]. This acquisition included the executives and systems mentioned in the question [39677_1997.txt::chunk000017].
- **Your check:** 

> …ce with the Company's plan to develop active adult communities at various properties, the Company acquired, on October 3, 1997, key executives, systems and software from Hilcoast Development Corp. (Hilcoast), the developers of Century Village, in exchange for 75,000 shares of Avatar common stock. This acquisition was accounted for as a purchase. Additionally, Avatar acquired an option to purchase from a direct wholly owned subsidiary of Hilcoast, all rights to u… (`39677_1997.txt::chunk000054`)

### t-062: How many centers did USG's L&W Supply close during 2008?

- **Expected:** 54.
- **System said:** USG's L&W Supply closed 54 centers during 2008 [757011_2008.htm::chunk000081][757011_2008.htm::chunk000009][757011_2008.htm::chunk000055][757011_2008.htm::chunk000002][757011_2008.htm::chunk000143][757011_2008.htm::chunk000078][757011_2008.htm::chunk000062].
- **Your check:** 

> …fect on compliance with the financial covenant under our amended and restated secured credit facility or other terms of our outstanding indebtedness. As part of L&W Supply’s ongoing efforts to reduce its cost structure in light of market conditions, it closed 54 centers during 2008, 30 of which were closed during the fourth quarter. These closures have been widely dispersed throughout the markets L&W Supply serves. L&W Supply opened five new centers during 2… (`757011_2008.htm::chunk000055`)

### t-040: Which company operates the oil and gas properties of Mewbourne Energy Partners 05-A, according to its 2012 10-K?

- **Expected:** Mewbourne Oil Company (MOC).
- **System said:** According to the 2012 10-K, Mewbourne Oil Company (MOC) operates the oil and gas properties owned by the Partnership [1282723_2012.htm::chunk000037].
- **Your check:** 

> …ions The Partnership was organized on February 14, 2005 in accordance with the laws of the state of Delaware. MD, a Delaware Corporation, has been appointed as the Registrant’s managing general partner. MD has no significant equity interest in the Registrant. Mewbourne Oil Company (MOC) is operator of oil and gas properties owned by the Partnership. Mewbourne Holdings, Inc. is the parent of both MD and MOC. Substantially all transactions are with MD and MOC. In the ord… (`1282723_2012.htm::chunk000017`)

### t-073: When did Clorox's Venezuela subsidiary announce it was stopping operations, according to its fiscal 2017 10-K?

- **Expected:** September 22, 2014.
- **System said:** According to Clorox's fiscal 2017 10-K, the Company's Venezuela subsidiary announced it was discontinuing its operations on September 22, 2014 [21076_2017.htm::chunk000058].
- **Your check:** 

> … material variation between the Company’s financial projections and its actual results may adversely affect the Company’s future profitability, cash flows and stock price. The Company is subject to risks related to its discontinued operations in Venezuela. On September 22, 2014, the Company’s Venezuela subsidiary announced that it was discontinuing its operations, effective immediately, and seeking to sell its assets. On September 26, 2014, the Company reported that Venezue… (`21076_2017.htm::chunk000058`)

### t-020: What interest rate do the president's loans to Virtual Interactive Technologies carry, according to its 2013 10-K?

- **Expected:** 6% per annum.
- **System said:** According to the 2013 10-K for Virtual Interactive Technologies Corp., the loans made by the president carry an interest rate of 6% per annum [1536089_2013.htm::chunk000041][1536089_2013.htm::chunk000042][1536089_2013.htm::chunk000054][1536089_2013.htm::chunk000024][1536089_2013.htm::chunk000053][1536089_2013.htm::chunk000023].
- **Your check:** 

> …the Company’s president. On November 28, 2011, the Company President loaned $35,000 to the Company and the Company issued a promissory note in the amount of $35,000. The promissory note is unsecured, bears interest at 6% per annum, and matures on December 31, 2013. On April 24, 2013, the Company entered into a debt refinancing arrangement with the President such that the original note plus accrued interest as of Apri… (`1536089_2013.htm::chunk000041`)

### t-009: What was Westamerica's average number of full-time equivalent staff in 1993?

- **Expected:** 905.
- **System said:** Westamerica's average number of full-time equivalent staff in 1993 was 905 [311094_1993.txt::chunk000052].
- **Your check:** 

> … average assets per full-time equivalent staff was $2.2 million in 1993 compared to $1.8 million in 1992; the Company strategy to improve efficiency can be clearly seen in the reduction of the average number of full-time equivalent staff from 1,092 in 1992 to 905 in 1993. PROVISION FOR INCOME TAX… (`311094_1993.txt::chunk000052`)

### t-086: What are the four pillars of Weis Markets' sustainability strategy, according to its 2020 10-K?

- **Expected:** Green design, natural resource conservation, food and agricultural impact, social responsibility.
- **System said:** According to Weis Markets' 2020 10-K, the four pillars of its sustainability strategy are green design, natural resource conservation, food and agricultural impact, and social responsibility [105418_2020.htm::chunk000028].
- **Your check:** 

> …s strategic decisions and financial returns. Focus on Sustainability Strategies - The Company strives to be good stewards of the environment and makes this an important part of its overall mission. Its sustainability strategy operates under four key pillars: green design, natural resource conservation, food and agricultural impact and social responsibility. The goal of the sustainability strategy is to reduce the Company’s overall carbon footprint by reducing greenho… (`105418_2020.htm::chunk000028`)

### t-002: In which city was Northern Trust Bank of California headquartered in 1995?

- **Expected:** Santa Barbara.
- **System said:** Northern Trust Bank of California was headquartered in Santa Barbara in 1995 [73124_1995.txt::chunk000003].
- **Your check:** 

> …rn Trust Bank of Texas N.A., headquartered in Dallas. It had six office locations and total assets of approximately $456 million at December 31, 1995. The Corporation's California banking subsidiary, Northern Trust Bank of California N.A., is headquartered in Santa Barbara. At December 31, 1995, it had six office locations and total assets of approximately $288 million. The Corporation has several nonbank subsidiaries. Among them are Northern Trust Securities, Inc. whi… (`73124_1995.txt::chunk000003`)

### t-080: How many shares did View Tech issue to buy VistaTel?

- **Expected:** 52,857 shares.
- **System said:** View Tech issued 52,857 shares of common stock to buy VistaTel [746210_1996.txt::chunk000085][746210_1996.txt::chunk000032][746210_1997.txt::chunk000065].
- **Your check:** 

> …assets of VistaTel International, Inc., ("VistaTel") a private company, based in Boca Raton, Florida, which was a supplier of video conferencing products and services within the state of Florida and was one of PictureTel's national resellers. View Tech issued 52,857 shares of common stock, valued at $7.00 per share, to the sole shareholder of VistaTel. The excess of the acquisition price over the net assets acquired of approximately $339,000 was accounted for as… (`746210_1997.txt::chunk000065`)

### t-044: What is the exercise price of PFSweb's preferred stock purchase rights, according to its 2012 10-K?

- **Expected:** $314.90.
- **System said:** According to the 2012 10-K, the exercise price for PFSweb's preferred stock purchase rights is $314.90 [1095315_2012.htm::chunk000141].
- **Your check:** 

> … of the Company’s common stock outstanding on July 6, 2000 and each share of common stock issued thereafter. Each Right entitles the registered shareholders to purchase from the Company one one-thousandth of a share of preferred stock at an exercise price of $314.90, subject to adjustment. The Rights are not currently exercisable, but would become exercisable if certain events occurred relating to a person or group acquiring or attempting to acquire 23 percent o… (`1095315_2012.htm::chunk000141`)

### t-058: What interest rate do Ryerson's 2015 Notes pay, according to its 2011 10-K?

- **Expected:** 12% per annum.
- **System said:** According to the 2011 10-K, Ryerson's 2015 Notes bear interest at a rate of 12% per annum [1481582_2011.htm::chunk000087].
- **Your check:** 

> …, of LIBOR plus 7.375% per annum. The 2015 Notes bear interest at a rate of 12% per annum. The Ryerson Notes are fully and unconditionally guaranteed on a senior secured basis by certain of Ryerson’s existing and future subsidiaries (including those existing and future domestic … (`1481582_2011.htm::chunk000087`)

### t-001: How much in total assets did Northern Trust's Arizona bank have at the end of 1995?

- **Expected:** Approximately $315 million.
- **System said:** Northern Trust's Arizona bank had total assets of approximately $315 million at the end of 1995 [73124_1995.txt::chunk000003].
- **Your check:** 

> …two offices located throughout Florida, with total assets of approximately $1.8 billion. The Corporation's Arizona banking subsidiary, Northern Trust Bank of Arizona N.A., is headquartered in Phoenix and at December 31, 1995 had total assets of approximately $315 million and served clients from five office locations. The Corporation has a Texas banking subsidiary, Northern Trust Bank of Texas N.A., headquartered in Dallas. It had six office locations and tota… (`73124_1995.txt::chunk000003`)

### t-066: Which company agreed to indemnify Revlon against income taxes under the tax sharing agreement, in its 1998 10-K?

- **Expected:** Mafco Holdings.
- **System said:** Mafco Holdings agreed to indemnify Revlon against income taxes under the tax sharing agreement [887921_1998.txt::chunk000178][887921_1998.txt::chunk000115].
- **Your check:** 

> …o Holdings. Revlon, Inc. also may be included in certain state and local tax returns of Mafco Holdings or its subsidiaries. In June 1992, Holdings, Revlon, Inc. and certain of its subsidiaries, and Mafco Holdings entered into a tax sharing agreement (as subsequently amended, the "Tax Sharing … (`887921_1998.txt::chunk000115`)
