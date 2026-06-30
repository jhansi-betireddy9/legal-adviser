import os
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool
# Configure the Gemini LLM
gemini_llm = LLM(
    model="gemini/gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.4,
)

# Custom Legal Research Tool
@tool("Legal Research Tool")
def legal_research_tool(query: str) -> str:
    """Searches for relevant legal information, regulations, and precedents
    based on the provided legal query. Use this tool to find applicable laws,
    regulatory frameworks, and legal principles relevant to the scenario."""
    legal_knowledge = {
        "gdpr": (
            "GDPR (General Data Protection Regulation) - EU regulation effective May 2018. "
            "Key principles: lawful basis for processing, data minimization, purpose limitation, "
            "storage limitation, accountability. Fines up to 4% of annual global turnover or "
            "20 million EUR. Requires explicit consent for data processing. Data subjects have "
            "rights to access, rectification, erasure, portability. Data Protection Impact "
            "Assessments required for high-risk processing."
        ),
        "ccpa": (
            "CCPA (California Consumer Privacy Act) - Effective January 2020, amended by CPRA 2023. "
            "Applies to businesses with >$25M revenue, or processing 100k+ consumers' data, or "
            "earning 50%+ revenue from selling personal info. Consumer rights: right to know, "
            "right to delete, right to opt-out of sale, right to non-discrimination. "
            "Fines: $2,500 per unintentional violation, $7,500 per intentional violation."
        ),
        "employment": (
            "Employment law key areas: At-will employment doctrine, wrongful termination, "
            "discrimination (Title VII, ADA, ADEA), wage and hour laws (FLSA), "
            "non-compete agreements (FTC 2024 rule), employee classification, "
            "workplace safety (OSHA), family and medical leave (FMLA), "
            "whistleblower protections, trade secret law (DTSA)."
        ),
        "contract": (
            "Contract law essentials: Offer, acceptance, consideration, capacity, legality. "
            "Key clauses to review: indemnification, limitation of liability, termination, "
            "intellectual property assignment, non-compete/non-solicitation, "
            "confidentiality, dispute resolution (arbitration vs litigation), "
            "governing law, force majeure, warranty disclaimers."
        ),
        "ip": (
            "Intellectual Property: Patents (utility, design, plant), Trademarks, "
            "Copyrights, Trade Secrets. Key considerations: ownership assignment in "
            "employment, work-for-hire doctrine, licensing terms, open source compliance, "
            "patent infringement risks, trademark registration and enforcement."
        ),
    }

    query_lower = query.lower()
    results = []
    for topic, info in legal_knowledge.items():
        if topic in query_lower or any(
            keyword in query_lower
            for keyword in topic.split()
        ):
            results.append(info)

    if not results:
        results.append(
            "General legal principle: Always consult jurisdiction-specific regulations. "
            "Consider statutory requirements, case law precedents, regulatory guidance, "
            "and industry best practices. Assess both civil and criminal liability exposure."
        )

    return "\n\n".join(results)
# Agent 1: Legal Researcher
legal_researcher = Agent(
    role="Senior Legal Researcher",
    goal=(
        "Research and identify all relevant laws, regulations, legal precedents, "
        "and regulatory frameworks applicable to the given legal scenario"
    ),
    backstory=(
        "You are an experienced legal researcher with 15 years of experience across "
        "corporate law, regulatory compliance, and contract law. You excel at finding "
        "relevant statutes, case law, and regulatory guidance. You always cite specific "
        "laws and regulations by name."
    ),
    llm=gemini_llm,
    tools=[legal_research_tool],
    verbose=True,
    allow_delegation=False,
    max_retry_limit=2,
)
# Agent 2: Risk and Compliance Analyst
risk_analyst = Agent(
    role="Risk and Compliance Analyst",
    goal=(
        "Analyze the legal research findings and identify all potential risks, "
        "compliance gaps, and liabilities with severity ratings"
    ),
    backstory=(
        "You are a meticulous risk analyst with a background in regulatory compliance "
        "and corporate governance. You specialize in identifying legal exposure, rating "
        "risks by severity (Critical, High, Medium, Low), and mapping compliance gaps "
        "to specific regulatory requirements."
    ),
    llm=gemini_llm,
    verbose=True,
    allow_delegation=False,
    max_retry_limit=2,
)
# Agent 3: Senior Legal Advisor
senior_advisor = Agent(
    role="Senior Legal Advisor",
    goal=(
        "Synthesize the research and risk analysis into a clear, actionable legal "
        "opinion with specific recommendations and next steps"
    ),
    backstory=(
        "You are a senior corporate counsel with 20 years of experience advising "
        "companies on complex legal matters. You are known for providing clear, "
        "practical legal opinions that balance legal risk with business objectives. "
        "You always structure your opinions with an executive summary, detailed "
        "analysis, risk ratings, and actionable recommendations."
    ),
    llm=gemini_llm,
    verbose=True,
    allow_delegation=False,
    max_retry_limit=2,

)
    # Task 1: Legal Research
research_task = Task(
    description=(
        "Conduct thorough legal research on the following scenario:\n\n"
        "{scenario}\n\n"
        "Use the Legal Research Tool to find all applicable laws, regulations, "
        "and legal precedents. Identify the relevant jurisdictions and regulatory "
        "bodies. Provide a comprehensive research summary with specific citations."
    ),
    expected_output=(
        "A detailed legal research report containing: applicable laws and regulations "
        "with specific citations, relevant jurisdictions, key legal principles that "
        "apply, and any relevant precedents or regulatory guidance."
    ),
    agent=legal_researcher,
)
# Task 2: Risk Analysis
risk_task = Task(
    description=(
        "Based on the legal research provided, conduct a comprehensive risk and "
        "compliance analysis. Identify all potential legal risks, compliance gaps, "
        "and liabilities. Rate each risk by severity (Critical, High, Medium, Low) "
        "and likelihood. Map each risk to the specific regulation or law it relates to."
    ),
    expected_output=(
        "A structured risk assessment containing: a risk matrix with severity and "
        "likelihood ratings, specific compliance gaps identified, potential financial "
        "exposure estimates where applicable, and regulatory penalties that could apply."
    ),
    agent=risk_analyst,
)
# Task 3: Legal Opinion
opinion_task = Task(
    description=(
        "Synthesize the legal research and risk analysis into a comprehensive legal "
        "opinion. Structure it with: Executive Summary, Detailed Analysis (organized "
        "by issue), Risk Ratings, Recommended Actions (prioritized), and Next Steps. "
        "Make recommendations practical and actionable for a business audience."
    ),
    expected_output=(
        "A professionally structured legal opinion in markdown format with: "
        "Executive Summary, Detailed Legal Analysis, Risk Assessment Summary, "
        "Prioritized Recommendations, and Immediate Next Steps. Each recommendation "
        "should include estimated timeline and responsible party."
    ),
    agent=senior_advisor,
    output_file="legal_opinion.md",
)

# Assemble the Crew
legal_crew = Crew(
    agents=[legal_researcher, risk_analyst, senior_advisor],
    tasks=[research_task, risk_task, opinion_task],
    process=Process.sequential,
    verbose=True,
)

if __name__ == "__main__":
    scenario = input("Describe your legal scenario:\n> ")
    if not scenario.strip():
        scenario = (
            "Our startup wants to collect and sell anonymized user browsing data "
            "to third-party advertisers. We have users in the EU and California. "
            "What are the legal implications and what do we need to comply with?"
        )
        print(f"\nUsing sample scenario: {scenario}\n")

    print("\n" + "=" * 60)
    print("CORPORATE LEGAL ADVISER - Multi-Agent Analysis")
    print("=" * 60 + "\n")

    result = legal_crew.kickoff(inputs={"scenario": scenario})

    print("\n" + "=" * 60)
    print("LEGAL OPINION COMPLETE")
    print("=" * 60)
    print("\nFull opinion saved to: legal_opinion.md")
    print("\n--- EXECUTIVE SUMMARY ---\n")
    print(result.raw[:2000] if len(result.raw) > 2000 else result.raw)