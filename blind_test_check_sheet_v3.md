# Blind test: check sheet

For each question: does the passage support the expected answer, and is the verdict on the system's answer fair? Mark it `ok` or `no`.

The first part holds every text answer marked wrong; the second, 20 random answers marked correct.

## Marked wrong

### t-009: How long must OrthAlliance employees have worked there to join its 401(k) plan, according to its 2000 10-K?

- **Expected:** At least twelve months.
- **System said:** According to the supplied context, employees must have worked for **6 months** to join the 401(k) plan. This information is found in a document related to CIK 943061 (OrthAlliance/USON) from the fiscal year 2000 [943061_2000.txt::chunk000116]. *Note: The other provided contexts refer to different companies (Alliant Energy, Unified Grocers, Global Partners LP, Bread Financial Holdings, Alliance Resource Partners, Greensteel/Alliance, Rentech Nitro
- **Why marked wrong:** another company's plan (US Oncology)
- **Your check:** 

> …ive shares (in thousands) include the following: 17. 401(K) PLAN The Company administrates a voluntary retirement plan ("the Plan") under section 401(k) of the Internal Revenue Code. The Plan covers all eligible, non-highly compensated employees with at least twelve months of employment with the Company. Currently, the Plan does not provide for Company matching contributions.… (`1039139_2000.txt::chunk000120`)

### t-041: By how much did PRIMEDIA increase its credit facilities in March 1999?

- **Expected:** $250 million (to $1.65 billion).
- **System said:** Based on the supplied context, PRIMEDIA increased its credit facilities by **$135,000** in March 1999. This increase is represented by the addition of a "$135,000 Tranche B Revolving Loan Facility" to the existing "$675,000 Tranche A Revolving Loan Commitment" under the Amended Credit Facility completed on March 11, 1999 [884382_1999.txt::chunk000076]. Note: the filing states amounts in this section in thousands, so $135,000 stands for $135 milli
- **Why marked wrong:** gives the size of one loan part, not the increase
- **Your check:** 

> …ts. The aggregate purchase price was approximately $35,000 and was financed primarily through borrowings under the Company's Credit Facilities. On March 11, 1999, the Company completed an amendment and restatement of its Credit Facilities to increase them by $250,000 to $1,650,000. The final maturity date is July 31, 2004. Additionally, the Company entered into a separate $150,000 bank revolving credit facility with a final maturity on December 30, 1999. There ar… (`1035485_1998.txt::chunk000111`)

### t-051: For which company did SyntheMed's Mr. Hickey work from 1975 to 1994, according to its 2009 10-K?

- **Expected:** Johnson & Johnson.
- **System said:** According to the supplied context, Mr. Hickey worked for **Q Comm International** from 1993 to 2007 [1301838_2010.htm::chunk000053]. The provided documents do not contain information regarding his employment from 1975 to 1994.
- **Why marked wrong:** another person at another company
- **Your check:** 

> …our company, Mr. Hickey was founder and president of Roberts Healthcare Resources, Inc., a company engaged in project consulting to Fortune 500 and leading edge companies in the healthcare industry. From 1975 to 1994, Mr. Hickey served in various positions at Johnson & Johnson. From 1992 to 1994, Mr. Hickey was Vice President, Marketing and Director of Ethicon, Inc., a unit of Johnson & Johnson. Mr. Hickey is a graduate of the University of Scranton and received a Masters … (`889428_2009.htm::chunk000032`)

### t-073: When does the amended guidance on variable interest entities take effect for Gilman Ciocia, according to its fiscal 2010 10-K?

- **Expected:** July 1, 2010.
- **System said:** According to the fiscal 2010 10-K for Gilman Ciocia, the amended guidance on Variable Interest Entities takes effect for interim and annual periods ending after September 15, 2009 [914142_2010.htm::chunk000111].
- **Why marked wrong:** gives the date of a different accounting change
- **Your check:** 

> …hould be consolidated. It also requires a company to provide additional disclosures about its involvement with VIE’s and any significant changes in risk exposure due to that involvement. The requirements of the amended accounting guidance are effective for us July 1, 2010 and early adoption is prohibited. We are currently assessing the impact this amended accounting guidance will have on our consolidated financial statements. In December 2007, the FASB amended its gui… (`914142_2010.htm::chunk000112`)

### t-097: What kind of damages do lawsuits against Ceres Group often ask for, according to its 2005 10-K?

- **Expected:** Punitive damages.
- **System said:** According to the 2005 10-K, lawsuits against Ceres Group often ask for damages related to causes of action such as breach of contract and bad faith [215403_2005.htm::chunk000159]. The document also notes that plaintiffs in a specific California lawsuit sought class action certification on behalf of individuals who purchased group health insurance [215403_2005.htm::chunk000159].
- **Why marked wrong:** names causes of action, not punitive damages
- **Your check:** 

> …d future litigation may result in financial losses, harm our reputation and require the dedication of significant resources. We are regularly involved in litigation. This litigation typically involves our activities as an insurer and often includes claims for punitive damages. In recent years, many insurance companies, including us, have been named as defendants in class action lawsuits relating to market conduct or sales activities. Based on current information, … (`215403_2005.htm::chunk000046`)

## Marked correct (random 20)

### t-024: How many part-time employees did Mothers Work have, according to its 1997 10-K?

- **Expected:** Approximately 1,490.
- **System said:** According to the 1997 10-K, Mothers Work had approximately 1,490 part-time employees [896985_1997.txt::chunk000022].
- **Your check:** 

> …full-time and approximately 1,490 part-time employees. None of the Company's employees is covered by a collective bargaining agreement. The Company believes that its relationship with its employees is good. Executive Officers of the … (`896985_1997.txt::chunk000022`)

### t-014: What has the growth of environmental laws done to demand for Matrix Service's products and services, according to its 1997 10-K?

- **Expected:** It has increased demand for some of them.
- **System said:** According to the 1997 10-K, the proliferation of environmental laws has led to an increase in the demand for some of Matrix Service's products and services [866273_1997.txt::chunk000029]. Additionally, increasingly stringent federal and state regulations regarding air, soil, and water contamination have led AST owners to rely on service companies like Matrix Service to provide more preventive maintenance and equip their tanks with pollution contr
- **Your check:** 

> …nvironmental, safety and health agencies and authorities. Although the Company believes that its operations are in material compliance with such laws and regulations, there can be no assurance that significant costs and liabilities will not be incurred due to increasingly stringent environmental restrictions and limitations. Historically, however, the cost of measures taken to comply with these laws has not had a material adverse effect on the financial condition… (`866273_1997.txt::chunk000029`)

### t-046: What pre-tax gain did Advest Group make on the two sales of the Advantage Family of Funds in 1995?

- **Expected:** $9.3 million.
- **System said:** Advest Group realized a pre-tax gain of $9.3 million from the two sales of the Advantage Family of Funds in 1995 [319489_1995.txt::chunk000002].
- **Your check:** 

> … related to the six taxable and three non-taxable funds, respectively, in the Advantage Family of Funds ("Funds") were sold to two other unrelated third parties for total consideration of $11.2 million. Net of expenses, the Company realized a pre-tax gain of $9.3 million from the two transactions. The total gain from all sales was $10.1 million and is reported separately on the 1995 Consolidated Statement of Earnings. (2) Advest is engaged in a broad range of… (`319489_1995.txt::chunk000002`)

### t-021: Which firm audited Oscient Pharmaceuticals in 2007?

- **Expected:** Ernst & Young LLP.
- **System said:** Ernst & Young LLP audited Oscient Pharmaceuticals in 2007 [356830_2007.htm::chunk000213][356830_2007.htm::chunk000234].
- **Your check:** 

> …atements of operations, shareholders’ (deficit) equity, and cash flows for each of the three years in the period ended December 31, 2007 of Oscient Pharmaceuticals Corporation and our report dated February 4, 2008 expressed an unqualified opinion thereon. /s/ Ernst & Young LLP Boston, Massachusetts February 4, 2008 Item 9B. ## Item 9B Item 9B. OTHER INFORMATION None. PART III Item 10. ## Item 10 Item 10. Directors, Executive Officers and Corporate Governance Ex… (`356830_2007.htm::chunk000213`)

### t-096: Why were CMOs developed, according to Thistle Group Holdings' 2002 10-K?

- **Expected:** Because investors worried about uncertain cash flows from the borrowers' prepayment option.
- **System said:** According to Thistle Group Holdings' 2002 10-K, CMOs were developed in response to investor concerns regarding the uncertainty of cash flows associated with the prepayment option of the underlying mortgagor [1058539_2002.txt::chunk000024].
- **Your check:** 

> …in a range and have varying maturities. The underlying pool of mortgages can be composed of either fixed-rate or adjustable- rate loans. As a result, the risk characteristics of the underlying pool of mortgages (i.e., fixed-rate or adjustable rate) as well as prepayment risk, are passed on to the certificate holder. Thus, the life of a mortgage-backed pass-through security thus approximates the life of the underlying mortgages. The Bank's mortgage-related securi… (`1058539_2002.txt::chunk000024`)

### t-085: How much did City National spend on Year 2000 matters in 1999?

- **Expected:** Approximately $2.4 million.
- **System said:** City National spent approximately $2.4 million on Year 2000 matters in 1999 [201461_1999.txt::chunk000051].
- **Your check:** 

> …gement will continue to monitor all business processes, including interaction with the Company's customers, vendors, and other third parties, throughout 2000 to address any issues and ensure all processes continue to function properly. In 1999, approximately $2.4 million was directly and indirectly expensed on Year 2000 matters compared with $1.7 million in 1998. This amount excludes hardware and software that was replaced in the normal course of business. Total dire… (`201461_1999.txt::chunk000051`)

### t-089: Into how many business divisions was Sybase organized in 1999?

- **Expected:** Four.
- **System said:** Sybase was organized into four business divisions in 1999 [768262_1999.txt::chunk000018]. These divisions were Enterprise Solutions (ESD), Mobile and Embedded Computing (MEC), Internet Applications (IAD), and Business Intelligence (BID) [768262_1999.txt::chunk000018]. The company realigned its structure into these four divisions in January 1999 [768262_1999.txt::chunk000051]. Additionally, the company is described as being organized into four sep
- **Your check:** 

> …e Code. Discretionary Company contributions are based on achieving certain operating profit goals. There were no such discretionary Company contributions made in 1999, 1998 or 1997. NOTE NINE: SEGMENT AND GEOGRAPHICAL INFORMATION The Company is organized into four separate business divisions, each of which maintains financial accountability for its operating results, dedicated product development and engineering, sales and product marketing, partner relationsh… (`768262_1999.txt::chunk000082`)

### t-058: Over how many years do Coach's stock options generally vest, according to its 2007 10-K?

- **Expected:** Three.
- **System said:** According to Coach's 2007 10-K, stock options generally vest ratably over three years [1116132_2007.htm::chunk000102].
- **Your check:** 

> … its Board of Directors. These plans were approved by Coach’s stockholders. The exercise price of each stock option equals the market price of Coach’s stock on the date of grant and generally has a maximum term of 10 years. Options generally vest ratably over three years. Share awards are restricted and subject to forfeiture until the retention period is completed. The retention period is generally three years. For options granted under Coach’s stock option pla… (`1116132_2007.htm::chunk000102`)

### t-035: Which subsidiary owns Belk's trademarks, according to its 2003 10-K?

- **Expected:** Belk Stores Services, Inc.
- **System said:** According to the 2003 10-K, Belk Stores Services, Inc. owns all of the principal trademarks and service marks now used by the Company, including “Belk” and “All for You” [1051771_2003.htm::chunk000015].
- **Your check:** 

> … and direct merchant firms, including Federated Department Stores, Inc., Wal-Mart Stores, Inc., Kohl’s Corporation, The May Department Stores Company, Dillard’s, Inc., Sak’s, Inc., Sears Roebuck & Co. and J.C. Penney Company, Inc. Trademarks and Service Marks Belk Stores Services, Inc. owns all of the principal trademarks and service marks now used by the Company, including “Belk” and “All for You”. These marks are registered with the United States Patent and Trademark Office… (`1051771_2003.htm::chunk000015`)

### t-072: Which EITF issue covers the pro rata method of consolidation, according to NTS-Properties VII's 2001 10-K?

- **Expected:** Issue No. 00-1.
- **System said:** According to NTS-Properties VII's 2001 10-K, the EITF issue that covers the pro rata method of consolidation is Issue No. 00-1, titled "Applicability of the Pro Rata Method of Consolidation to Investments in Certain Partnerships and Other Unincorporated Joint Ventures." [814222_2001.htm::chunk000045][814222_2001.htm::chunk000029][814222_2001.htm::chunk000007]
- **Your check:** 

> … the most meaningful presentation of assets, liabilities, revenues, expenses and cash flows given the commonality of our operations. The Emerging Issues Tasks Force ("EITF") of the Financial Accounting Standards Board ("FASB") reached a consensus on Issue No. 00-1, "Applicability of the Pro Rata Method of Consolidation to Investments in Certain Partnerships and Other Unincorporated Joint Ventures." The EITF reached a consensus that a proportionate gross financ… (`814222_2001.htm::chunk000045`)

### t-019: How many CD-ROM devices can a workgroup share with Microtest's DiscPort XL?

- **Expected:** Up to 7.
- **System said:** Microtest's DiscPort XL allows users in a workgroup environment to share up to 7 CD-ROM devices [891920_1996.txt::chunk000018].
- **Your check:** 

> …d Nakamichi 4x8X changer. The Company expanded the DiscPort line in 1996 with the introduction of DiscPort XL, the next generation, high performance CD-ROM networking solution for workgroups. This product allows users in a workgroup environment to share up to 7 CD-ROM devices. The DiscPort XL features DiscView(R) PRO management software and offers dynamic security, lets the user auto-mount CDs instantly and share them using as little as 1.5K of RAM per disc… (`891920_1996.txt::chunk000018`)

### t-010: In which years did the General Accounting Office issue reports on nursing homes, according to Senior Housing Properties Trust's 2003 10-K?

- **Expected:** 1999, 2000 and 2003.
- **System said:** According to Senior Housing Properties Trust's 2003 10-K, the General Accounting Office issued reports on nursing homes in 1999, 2000, and 2003 [1075415_2003.htm::chunk000030].
- **Your check:** 

> …, the U.S. Department of Health and Human Services Office of Inspector General issued several reports concerning quality of care in nursing homes, and the General Accounting Office issued reports in 1999, 2000 and 2003 which recommended that CMS and the states strengthen their compliance and enforcement practices, including federal oversight of states, to better ensure that nursing homes provide adeq… (`1075415_2003.htm::chunk000030`)

### t-044: How many employees did First Financial Bancorp, the Cincinnati bank, have at the end of 2017?

- **Expected:** 1,366 full-time and part-time employees.
- **System said:** At the end of 2017, First Financial and its subsidiaries had 1,366 full-time and part-time employees [708955_2017.htm::chunk000005].
- **Your check:** 

> …, through its website, www.bankatfirst.com under the “Investor Relations” link, under “Financial Reporting.” Copies of such reports also can be found on the SEC’s website at www.sec.gov. Employees At December 31, 2017, First Financial and its subsidiaries had 1,366 full-time and part-time employees. Subsidiaries A listing of each of First Financial’s subsidiaries can be found in Exhibit 21 to this Form 10-K. Business Combinations In August 2015, First Financial… (`708955_2017.htm::chunk000005`)

### t-002: Under which agreement could Vornado lease a property to anyone if it stopped being a REIT, according to Vornado Operating Company's 1998 10-K?

- **Expected:** The Intercompany Agreement.
- **System said:** According to the Intercompany Agreement, if Vornado fails to qualify as a REIT and acquires a property, it would have the right to lease the property to any person or entity pursuant to any type of lease (including a master lease arrangement) or to operate the property itself without offering the Company an opportunity to become a lessee [1050080_1998.txt::chunk000018].
- **Your check:** 

> … master lease arrangement with Vornado only if the Company and Vornado are able to agree on mutually satisfactory lease terms. If in the future Vornado should fail to qualify as a REIT and thereafter acquired a property, Vornado would have the right under the Intercompany Agreement to lease the property to any person or entity pursuant to any type of lease (including a master lease arrangement) or to operate the property itself, in either case without offering the Company an op… (`1050080_1998.txt::chunk000018`)

### t-080: What does Einstein/Noah Bagel see as a key component in developing its two bagel brands, according to its 1996 10-K?

- **Expected:** A strong local and community-based effort that builds a close relationship between each store and its community.
- **System said:** According to its 1996 10-K, Einstein/Noah Bagel sees a strong local and community-based effort that encourages a close relationship between each store and its community as a key component in developing both the Einstein Bros. Bagels and Noah's New York Bagels brands [1007184_1996.txt::chunk000018].
- **Your check:** 

> … equity interest in the area developer at the same price applicable to the area developer. MARKETING AND COMPETITION The Company believes that a key component in developing both the Einstein Bros. Bagels and Noah's New York Bagels brands is a strong local and community- based effort that encourages a close relationship between each store and its community. The Company and its area developers utilize community involvement as a means of providing charitable service,… (`1007184_1996.txt::chunk000018`)

### t-091: At what percentage of the lowest trading price can Breathe eCig's March 6, 2015 note be converted?

- **Expected:** 58%.
- **System said:** Based on the supplied context, Breathe eCig's March 6, 2015 note can be converted at a price equal to **58%** of the lowest trading price of the Company’s common stock as reported on the OTCQB for the fifteen prior trading days including the day upon which a notice of conversion is delivered [1506503_2015.htm::chunk000198].
- **Your check:** 

> …atures on March 6, 2016. The investor is entitled, at its option, at any time, to convert all or any amount of the principal face amount of the note, then outstanding into shares of the Company’s common stock at a price for each share of common stock equal to 58% of the lowest trading price of the Company’s common stock as reported on the OTCQB for the fifteen prior trading days including the day upon which a notice of conversion is delivered. The note may b… (`1506503_2015.htm::chunk000198`)

### t-038: How much did Department 56 receive to settle its claims against Arthur Andersen, according to its 2001 10-K?

- **Expected:** $11.0 million, net and before taxes.
- **System said:** According to its 2001 10-K, Department 56 received net proceeds (before taxes) of $11.0 million in settlement of the litigation against Arthur Andersen and W. Robert Grafton [902270_2001.htm::chunk000064].
- **Your check:** 

> …nnection with the computer systems implementation work solicited and performed by Arthur Andersen LLP. On July 12, 2001, the Company dismissed all claims brought against W. Robert Grafton. On March 1, 2002, the Company received net proceeds (before taxes) of $11.0 million in settlement of all parties' claims. On March 5 and March 9, 2001 lawsuits seeking unspecified compensatory damages were filed against the Company and its Chairwoman and Chief Executive Officer Susa… (`902270_2001.htm::chunk000018`)

### t-054: How much did the six mortgage-backed securities that Pacific Capital Bancorp bought for community development in 1999 total?

- **Expected:** $8.5 million.
- **System said:** The six mortgage-backed securities that Pacific Capital Bancorp bought for community development in 1999 totaled $8.5 million [357264_1999.txt::chunk000035].
- **Your check:** 

> …s will always be necessary. Community Development: The Company searches actively for investments that support the development needs of communities within its marketplace. During 1999, for example, the Company purchased six mortgage-backed securities totaling $8.5 million that consisted of real estate loans to borrowers in its market areas who have incomes of less than 80% of median area income. In 1999, as in 1998 and 1997, the Company also invested as a limited part… (`357264_1999.txt::chunk000035`)

### t-069: How many record holders of its common stock did Delta Natural Gas have in August 2016?

- **Expected:** 1,381.
- **System said:** Delta Natural Gas had 1,381 record holders of its common stock as of August 26, 2016 [277375_2016.htm::chunk000034].
- **Your check:** 

> …nancial requirements and other relevant factors, including limitations imposed by our Series A Notes as described in Note 10 of the Notes to Consolidated Financial Statements. Our common stock is listed on NASDAQ and trades under the symbol “DGAS”. There were 1,381 record holders of our common stock as of August 26, 2016. The accompanying table sets forth, for the periods indicated, the high and low sales prices for the common stock on the NASDAQ stock market a… (`277375_2016.htm::chunk000034`)

### t-070: Where is Coastal Modular Buildings, which Modtech bought in March 1999, based?

- **Expected:** St. Petersburg, Florida.
- **System said:** Coastal Modular Buildings is based in St. Petersburg, Florida [1075066_2000.txt::chunk000062].
- **Your check:** 

> …stal Acquisition On March 22, 1999, the Company purchased 100% of the stock of Coastal Modular Buildings, Inc. ("Coastal"). Coastal designs and manufactures modular relocatable classrooms and other modular buildings for commercial use. Coastal is based in St. Petersburg, Florida. The acquisition of Coastal has been accounted for as a purchase and, accordingly, the results of operations of Coastal are included in the Company's consolidated statements of income from t… (`1075066_1999.txt::chunk000062`)
