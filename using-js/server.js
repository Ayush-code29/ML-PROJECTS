import dotenv from 'dotenv'
import express from 'express'
import { ChatGoogle } from '@langchain/google'

dotenv.config()

const app = express()
const PORT = process.env.PORT || 3000

app.use(express.json())

const model = new ChatGoogle({
    model: "gemini-3.5-flash-lite",
    apiKey: process.env.GOOGLE_API_KEY
})

// Test Gemini
const result = await model.invoke("Hello, I am Ayush")

console.log(result.content)

// Chat API
app.post('/chat', async (req, res) => {
    try {
        const { prompt } = req.body

        if (!prompt) {
            return res.status(400).json({
                error: "Prompt is required"
            })
        }

        const result = await model.invoke(prompt)

        res.json({
            message: result.content
        })

    } catch (error) {
        console.error(error)

        res.status(500).json({
            error: "AI response failed"
        })
    }
})

app.listen(PORT, () => {
    console.log(`AI server running on port ${PORT}`)
})
