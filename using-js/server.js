
import express from 'express'
import dotenv from 'dotenv'
import { ChatGoogleGenerativeAI } from '@langchain/google-genai'

dotenv.config()

const app = express()

const port = process.env.PORT || 3000

// Gemini Model
const model = new ChatGoogleGenerativeAI({
    model: "gemini-2.5-flash",
    apiKey: process.env.GOOGLE_API_KEY
})

// Middlewares
app.use(express.json())
app.use(express.urlencoded({ extended: true }))

// Health Check
app.get('/health', (req, res) => {
    res.status(200).json({
        success: true,
        message: "AI server is running!"
    })
})

// Chat API
app.post('/chat', async (req, res) => {
    try {
        const { prompt } = req.body

        if (!prompt) {
            return res.status(400).json({
                success: false,
                message: "Prompt is required"
            })
        }

        const result = await model.invoke(prompt)

        res.status(200).json({
            success: true,
            message: result.content
        })

    } catch (error) {
        console.error("AI Error:", error)

        res.status(500).json({
            success: false,
            message: "Something went wrong while generating response"
        })
    }
})

// Start Server
app.listen(port, () => {
    console.log(`AI server is running on port ${port}`)
})
